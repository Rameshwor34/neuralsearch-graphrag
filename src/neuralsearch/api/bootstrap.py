"""Build a ready-to-serve SearchService from cached data, embeddings and models.

Startup order matters: the embeddings are the slow part and they are cached on
disk after the first benchmark run, so a container restart takes seconds.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from neuralsearch import settings as cfg
from neuralsearch.api.service import SearchService

logger = logging.getLogger("neuralsearch.bootstrap")

#: Modes the service refuses to start without. Anything else that fails to
#: load is switched off, logged at ERROR and reported in /health and /metrics.
DEFAULT_REQUIRED_MODES = ("bm25", "dense", "hybrid")


class StartupError(RuntimeError):
    """A required search mode could not be loaded."""


def required_modes() -> tuple[str, ...]:
    """``NEURALSEARCH_REQUIRED_MODES``: comma-separated, ``none`` for no requirement."""
    modes: tuple[str, ...] = cfg.value("NEURALSEARCH_REQUIRED_MODES")
    return modes


def resolve_corpus(dataset: Any = None) -> Any:
    """Pick what to serve: the caller's choice, a customer corpus, or a benchmark.

    ``dataset`` may be a BEIR name or an already loaded corpus (a collection).

    ``NEURALSEARCH_CORPUS`` points at the customer's own documents (a folder, or
    a ``.jsonl``, ``.csv``, ``.txt``, ``.md`` or ``.pdf`` file) and wins over
    ``NEURALSEARCH_DATASET``, which names a BEIR benchmark (``scifact`` by default).
    An explicit ``dataset`` argument wins over both.
    """
    if dataset:
        return dataset
    corpus_path = cfg.value("NEURALSEARCH_CORPUS")
    if corpus_path:
        from neuralsearch.data.corpus import load_documents

        return load_documents(
            corpus_path,
            name=cfg.value("NEURALSEARCH_CORPUS_NAME") or None,
            max_words=cfg.value("NEURALSEARCH_CHUNK_WORDS"),
            overlap=cfg.value("NEURALSEARCH_CHUNK_OVERLAP"),
        )
    return cfg.value("NEURALSEARCH_DATASET")


#: Below this many passages ``auto`` keeps exact search: a brute-force scan of
#: 50k x 384 floats takes a few milliseconds, and exact beats approximate.
AUTO_HNSW_MIN_PASSAGES = 50_000


def dense_index_choice(passages: int) -> tuple[str, dict[str, Any]]:
    """Pick the dense index for the API from ``NEURALSEARCH_DENSE_INDEX``.

    ``auto`` (the default) uses exact ``flat`` search for collections under
    ``AUTO_HNSW_MIN_PASSAGES`` and our C++ HNSW above that (``flat`` if the C++
    core is not built). Any registry name (``flat``, ``own-hnsw``, ``hnswlib``,
    ``faiss-flat``, ``faiss-hnsw``) forces that index. HNSW indexes take
    ``NEURALSEARCH_HNSW_M`` (32), ``NEURALSEARCH_HNSW_EF_CONSTRUCTION`` (200)
    and ``NEURALSEARCH_HNSW_EF`` (80, recall 1.0 on SciFact).
    """
    from neuralsearch.dense.backends import INDEX_REGISTRY
    from neuralsearch.hnsw import available_backends

    choice = cfg.value("NEURALSEARCH_DENSE_INDEX")
    if choice != "auto" and choice not in INDEX_REGISTRY:
        known = ", ".join(["auto", *sorted(INDEX_REGISTRY)])
        raise ValueError(f"NEURALSEARCH_DENSE_INDEX={choice!r} is not one of: {known}")
    if choice == "auto":
        big = passages >= AUTO_HNSW_MIN_PASSAGES
        choice = "own-hnsw" if big and "cpp" in available_backends() else "flat"
    if choice in {"flat", "faiss-flat"}:
        return choice, {}
    kwargs: dict[str, Any] = {
        "M": cfg.value("NEURALSEARCH_HNSW_M"),
        "ef_construction": cfg.value("NEURALSEARCH_HNSW_EF_CONSTRUCTION"),
        "ef_search": cfg.value("NEURALSEARCH_HNSW_EF"),
    }
    if choice == "own-hnsw":
        kwargs["compiler"] = "cpp" if "cpp" in available_backends() else "python"
    return choice, kwargs


def build_service(
    dataset: Any = None,
    model: str | None = None,
    device: str | None = None,
    include_graph: bool = True,
    include_rerank: bool = True,
) -> SearchService:
    """Load the corpus, encoders and indexes and return a warm service.

    Each mode loads on its own. A mode in ``NEURALSEARCH_REQUIRED_MODES``
    (bm25, dense and hybrid by default) that fails stops the start-up with
    the reason; any other failure switches that mode off, loudly.
    """
    from neuralsearch.bench.pipeline import BenchmarkRunner

    for note in cfg.unknown():
        logger.warning(note)
    cfg.check()  # every bad setting at once, before anything slow starts
    model = model or cfg.value("NEURALSEARCH_MODEL")
    device = device or cfg.value("NEURALSEARCH_DEVICE")
    required = required_modes()
    if not include_rerank and "rerank" in required:
        raise StartupError("rerank is required but include_rerank=False")
    if not include_graph and "graph" in required:
        raise StartupError("graph is required but include_graph=False")

    runner = BenchmarkRunner(
        resolve_corpus(dataset),
        model=model,
        device=device,
        tokenizer=cfg.value("NEURALSEARCH_TOKENIZER"),
        rerank_model=cfg.value("NEURALSEARCH_RERANK_MODEL"),
        rerank_int8=cfg.value("NEURALSEARCH_RERANK_INT8"),
    )
    retrievers: dict[str, Any] = {}
    disabled: dict[str, str] = {}
    first_text = next(iter(runner.text_by_id.values()), "") or "warm up"
    warm_query = " ".join(first_text.split()[:12])

    def load(mode: str, build: Callable[[], Any], needs: tuple[str, ...] = ()) -> Any:
        missing = [m for m in needs if m not in retrievers]
        if missing:
            reason = f"needs {' and '.join(missing)}, which did not load"
            if mode in required:
                raise StartupError(f"required mode {mode} cannot load: {reason}")
            disabled[mode] = reason
            logger.error("%s mode disabled: %s", mode, reason)
            return None
        try:
            retriever = build()
            # One search now, with words from the corpus so every stage has hits
            # to work on: models that load lazily (the reranker, the query
            # encoder) then fail here, at start-up, not on a user's request.
            retriever.search(warm_query, k=1)
        except Exception as exc:  # model download, missing extra, GPU problems
            reason = f"{type(exc).__name__}: {exc}"
            if mode in required:
                raise StartupError(f"required mode {mode} failed to load: {reason}") from exc
            disabled[mode] = reason
            logger.error("%s mode disabled: %s", mode, reason, exc_info=exc)
            return None
        retrievers[mode] = retriever
        return retriever

    bm25 = load("bm25", runner.bm25)

    def build_dense() -> Any:
        kind, index_kwargs = dense_index_choice(len(runner.doc_ids))
        dense = runner.dense(kind, **index_kwargs)
        batch = cfg.value("NEURALSEARCH_QUERY_BATCH")
        served: Any = dense
        encoder = getattr(served, "encoder", None)
        if batch > 1 and hasattr(encoder, "encode_queries"):
            from neuralsearch.dense.batching import QueryBatcher

            # Concurrent requests share one encoder call (see dense/batching.py).
            served.encoder = QueryBatcher(encoder, max_batch=batch)
        logger.info(
            "dense index: %s over %d passages",
            dense.index.stats()["backend"],
            len(runner.doc_ids),
            extra={"fields": {"index": kind, "passages": len(runner.doc_ids)}},
        )
        return dense

    dense = load("dense", build_dense)
    # Fuse the very retrievers served above, so hybrid uses the chosen dense
    # index and sees documents added at run time.
    alpha = cfg.value("NEURALSEARCH_HYBRID_DENSE_WEIGHT")
    fusion = cfg.value("NEURALSEARCH_HYBRID_FUSION")
    hybrid = load(
        "hybrid",
        lambda: runner.hybrid(
            parts=[bm25, dense],
            parallel=True,
            fusion=fusion,
            # Weight BM25 and dense; the fusion study (results/fusion) picked
            # 0.6 to 0.8 for dense on every set, and plain RRF lost on FiQA.
            weights=[1.0 - alpha, alpha],
            label=f"hybrid-{fusion}",
        ),
        needs=("bm25", "dense"),
    )
    base_mode = "hybrid" if hybrid is not None else "bm25"
    base: Any = retrievers.get(base_mode)

    if include_rerank:
        load("rerank", lambda: runner.rerank(base, depth=50), needs=(base_mode,))

    graph = None
    if include_graph:
        graph_retriever = load("graph", lambda: runner.graph(base, hops=2), needs=(base_mode,))
        if graph_retriever is not None:
            graph = graph_retriever.graph_obj
            # Graph expansion only on near-ties of the base ranking.
            load("router", lambda: _router(base, graph_retriever), needs=(base_mode, "graph"))

    if cfg.value("NEURALSEARCH_SPLADE"):
        load("splade", runner.splade)

    if cfg.value("NEURALSEARCH_COLBERT"):
        load(
            "colbert",
            lambda: runner.colbert(model=cfg.value("NEURALSEARCH_MODEL")),
            needs=("dense",),
        )

    if not retrievers:
        raise StartupError(f"no search mode loaded: {disabled}")

    live = make_live_index(runner, bm25=bm25, dense=dense, graph=graph)
    service = SearchService(
        corpus_ids=runner.doc_ids,
        texts=runner.text_by_id,
        retrievers=retrievers,
        graph=graph,
        corpus_name=runner.name,
        live=live,
        disabled_modes=disabled,
        passage_info=passage_info(runner),
    )
    if live is not None and live.store is not None:
        replayed = live.replay()
        if replayed["operations"]:
            logger.info("applied %d stored document change(s)", replayed["operations"])
    logger.info(
        "modes loaded: %s",
        ", ".join(service.modes),
        extra={"fields": {"modes": service.modes, "disabled": sorted(disabled)}},
    )
    return service


def _router(base: Any, graph_retriever: Any) -> Any:
    from neuralsearch.hybrid.router import RouterRetriever

    return RouterRetriever(base, graph_retriever, label="router")


def passage_info(runner: Any) -> dict[str, dict[str, Any]]:
    """Title and source file of each passage, for results and filters."""
    corpus = getattr(getattr(runner, "dataset", None), "corpus", None) or {}
    info: dict[str, dict[str, Any]] = {}
    for doc_id in runner.doc_ids:
        row = corpus.get(doc_id) or {}
        fields: dict[str, Any] = {"title": str(row.get("title") or "")}
        if row.get("source"):
            fields["source"] = str(row["source"])
        info[doc_id] = fields
    return info


def store_root(corpus_name: str) -> Any:
    """Where document changes for this corpus are kept.

    ``NEURALSEARCH_STORE`` names the parent folder (default ``<cache>/store``);
    each corpus gets its own subfolder, so switching corpora never mixes them.
    ``NEURALSEARCH_STORE=off`` keeps changes in memory only.
    """
    from pathlib import Path

    from neuralsearch.config import CACHE_DIR

    setting = cfg.value("NEURALSEARCH_STORE")
    if setting.lower() in {"off", "none", "0"}:
        return None
    base = Path(setting) if setting else CACHE_DIR / "store"
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in corpus_name) or "corpus"
    return base / safe


def make_live_index(runner: Any, bm25: Any, dense: Any, graph: Any) -> Any:
    """Wire the runner's indexes into a LiveIndex (None when writes are off)."""
    if bm25 is None:
        return None
    if not cfg.value("NEURALSEARCH_DOCUMENT_API"):
        return None
    from neuralsearch.api.store import DocumentStore, LiveIndex
    from neuralsearch.data.corpus import chunk_words

    max_words = cfg.value("NEURALSEARCH_CHUNK_WORDS")
    overlap = cfg.value("NEURALSEARCH_CHUNK_OVERLAP")
    root = store_root(runner.name)
    return LiveIndex(
        texts=runner.text_by_id,
        corpus_ids=list(runner.doc_ids),
        bm25=bm25,
        dense=dense,
        graph=graph,
        encode=(
            (lambda texts: runner.encoder().encode_passages(list(texts)))
            if dense is not None
            else None
        ),
        encoder_name=runner.encoder().spec.hf_name if dense is not None else "",
        chunk=lambda text: chunk_words(text, max_words=max_words, overlap=overlap),
        chunk_signature=f"words:{max_words}/{overlap}",
        store=DocumentStore(root) if root is not None else None,
    )
