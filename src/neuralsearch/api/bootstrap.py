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
    dense = runner.dense("flat")
    hybrid = runner.hybrid()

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

    return SearchService(
        corpus_ids=runner.doc_ids,
        texts=runner.text_by_id,
        retrievers=retrievers,
        graph=graph,
        corpus_name=runner.name,
    )
