"""Build a ready-to-serve SearchService from cached data, embeddings and models.

Startup order matters: the embeddings are the slow part and they are cached on
disk after the first benchmark run, so a container restart takes seconds.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

from neuralsearch.api.service import MODES, SearchService

logger = logging.getLogger("neuralsearch.bootstrap")

#: Modes the service refuses to start without. Anything else that fails to
#: load is switched off, logged at ERROR and reported in /health and /metrics.
DEFAULT_REQUIRED_MODES = ("bm25", "dense", "hybrid")


class StartupError(RuntimeError):
    """A required search mode could not be loaded."""


def required_modes() -> tuple[str, ...]:
    """``NEURALSEARCH_REQUIRED_MODES``: comma-separated, ``none`` for no requirement."""
    raw = os.environ.get("NEURALSEARCH_REQUIRED_MODES", "").strip().lower()
    if not raw:
        return DEFAULT_REQUIRED_MODES
    if raw in {"none", "-"}:
        return ()
    modes = tuple(dict.fromkeys(m.strip() for m in raw.split(",") if m.strip()))
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ValueError(
            f"NEURALSEARCH_REQUIRED_MODES has unknown mode(s) {unknown}; known: {', '.join(MODES)}"
        )
    return modes


def resolve_corpus(dataset: str | None = None) -> Any:
    """Pick what to serve: the caller's choice, a customer corpus, or a benchmark.

    ``NEURALSEARCH_CORPUS`` points at the customer's own documents (a folder, or
    a ``.jsonl``, ``.csv``, ``.txt``, ``.md`` or ``.pdf`` file) and wins over
    ``NEURALSEARCH_DATASET``, which names a BEIR benchmark (``scifact`` by default).
    An explicit ``dataset`` argument wins over both.
    """
    if dataset:
        return dataset
    corpus_path = os.environ.get("NEURALSEARCH_CORPUS", "").strip()
    if corpus_path:
        from neuralsearch.data.corpus import (
            DEFAULT_CHUNK_WORDS,
            DEFAULT_OVERLAP_WORDS,
            load_documents,
        )

        return load_documents(
            corpus_path,
            name=os.environ.get("NEURALSEARCH_CORPUS_NAME") or None,
            max_words=int(os.environ.get("NEURALSEARCH_CHUNK_WORDS", DEFAULT_CHUNK_WORDS)),
            overlap=int(os.environ.get("NEURALSEARCH_CHUNK_OVERLAP", DEFAULT_OVERLAP_WORDS)),
        )
    return os.environ.get("NEURALSEARCH_DATASET", "scifact")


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

    choice = os.environ.get("NEURALSEARCH_DENSE_INDEX", "auto").strip().lower() or "auto"
    if choice != "auto" and choice not in INDEX_REGISTRY:
        known = ", ".join(["auto", *sorted(INDEX_REGISTRY)])
        raise ValueError(f"NEURALSEARCH_DENSE_INDEX={choice!r} is not one of: {known}")
    if choice == "auto":
        big = passages >= AUTO_HNSW_MIN_PASSAGES
        choice = "own-hnsw" if big and "cpp" in available_backends() else "flat"
    if choice in {"flat", "faiss-flat"}:
        return choice, {}
    kwargs: dict[str, Any] = {
        "M": int(os.environ.get("NEURALSEARCH_HNSW_M", "32")),
        "ef_construction": int(os.environ.get("NEURALSEARCH_HNSW_EF_CONSTRUCTION", "200")),
        "ef_search": int(os.environ.get("NEURALSEARCH_HNSW_EF", "80")),
    }
    if choice == "own-hnsw":
        kwargs["compiler"] = "cpp" if "cpp" in available_backends() else "python"
    return choice, kwargs


def build_service(
    dataset: str | None = None,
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

    model = model or os.environ.get("NEURALSEARCH_MODEL", "bge-small-en-v1.5")
    device = device or os.environ.get("NEURALSEARCH_DEVICE", "auto")
    required = required_modes()
    if not include_rerank and "rerank" in required:
        raise StartupError("rerank is required but include_rerank=False")
    if not include_graph and "graph" in required:
        raise StartupError("graph is required but include_graph=False")

    runner = BenchmarkRunner(resolve_corpus(dataset), model=model, device=device)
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
    hybrid = load("hybrid", lambda: runner.hybrid(parts=[bm25, dense]), needs=("bm25", "dense"))
    base_mode = "hybrid" if hybrid is not None else "bm25"
    base: Any = retrievers.get(base_mode)

    if include_rerank:
        load("rerank", lambda: runner.rerank(base, depth=50), needs=(base_mode,))

    graph = None
    if include_graph:
        graph_retriever = load("graph", lambda: runner.graph(base, hops=2), needs=(base_mode,))
        if graph_retriever is not None:
            graph = graph_retriever.graph_obj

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


def store_root(corpus_name: str) -> Any:
    """Where document changes for this corpus are kept.

    ``NEURALSEARCH_STORE`` names the parent folder (default ``<cache>/store``);
    each corpus gets its own subfolder, so switching corpora never mixes them.
    ``NEURALSEARCH_STORE=off`` keeps changes in memory only.
    """
    from pathlib import Path

    from neuralsearch.config import CACHE_DIR

    setting = os.environ.get("NEURALSEARCH_STORE", "").strip()
    if setting.lower() in {"off", "none", "0"}:
        return None
    base = Path(setting) if setting else CACHE_DIR / "store"
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in corpus_name) or "corpus"
    return base / safe


def make_live_index(runner: Any, bm25: Any, dense: Any, graph: Any) -> Any:
    """Wire the runner's indexes into a LiveIndex (None when writes are off)."""
    if bm25 is None:
        return None
    if os.environ.get("NEURALSEARCH_DOCUMENT_API", "on").strip().lower() in {"off", "0"}:
        return None
    from neuralsearch.api.store import DocumentStore, LiveIndex
    from neuralsearch.data.corpus import (
        DEFAULT_CHUNK_WORDS,
        DEFAULT_OVERLAP_WORDS,
        chunk_words,
    )

    max_words = int(os.environ.get("NEURALSEARCH_CHUNK_WORDS", DEFAULT_CHUNK_WORDS))
    overlap = int(os.environ.get("NEURALSEARCH_CHUNK_OVERLAP", DEFAULT_OVERLAP_WORDS))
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
