"""Build a ready-to-serve SearchService from cached data, embeddings and models.

Startup order matters: the embeddings are the slow part and they are cached on
disk after the first benchmark run, so a container restart takes seconds.
"""

from __future__ import annotations

import os
from typing import Any

from neuralsearch.api.service import SearchService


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
    """Load the corpus, encoders and indexes and return a warm service."""
    from neuralsearch.bench.pipeline import BenchmarkRunner

    model = model or os.environ.get("NEURALSEARCH_MODEL", "bge-small-en-v1.5")
    device = device or os.environ.get("NEURALSEARCH_DEVICE", "auto")

    runner = BenchmarkRunner(resolve_corpus(dataset), model=model, device=device)
    bm25 = runner.bm25()
    kind, index_kwargs = dense_index_choice(len(runner.doc_ids))
    dense = runner.dense(kind, **index_kwargs)
    backend = dense.index.stats()["backend"]
    print(f"[api] dense index: {backend} over {len(runner.doc_ids)} passages")
    # Fuse the very retrievers served above, so hybrid uses the chosen dense
    # index and sees documents added at run time.
    hybrid = runner.hybrid(parts=[bm25, dense])

    retrievers: dict[str, Any] = {"bm25": bm25, "dense": dense, "hybrid": hybrid}

    if include_rerank:
        try:
            retrievers["rerank"] = runner.rerank(hybrid, depth=50)
        except Exception as exc:  # model download or GPU problems
            print(f"[api] rerank mode disabled: {exc}")

    graph = None
    if include_graph:
        try:
            graph_retriever = runner.graph(hybrid, hops=2)
            retrievers["graph"] = graph_retriever
            graph = graph_retriever.graph_obj
        except Exception as exc:
            print(f"[api] graph mode disabled: {exc}")

    live = make_live_index(runner, bm25=bm25, dense=dense, graph=graph)
    service = SearchService(
        corpus_ids=runner.doc_ids,
        texts=runner.text_by_id,
        retrievers=retrievers,
        graph=graph,
        corpus_name=runner.name,
        live=live,
    )
    if live is not None and live.store is not None:
        replayed = live.replay()
        if replayed["operations"]:
            print(f"[api] applied {replayed['operations']} stored document change(s)")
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
        encode=lambda texts: runner.encoder().encode_passages(list(texts)),
        encoder_name=runner.encoder().spec.hf_name,
        chunk=lambda text: chunk_words(text, max_words=max_words, overlap=overlap),
        chunk_signature=f"words:{max_words}/{overlap}",
        store=DocumentStore(root) if root is not None else None,
    )
