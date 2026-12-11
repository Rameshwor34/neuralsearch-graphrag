"""Build a ready-to-serve SearchService from cached data, embeddings and models.

Startup order matters: the embeddings are the slow part and they are cached on
disk after the first benchmark run, so a container restart takes seconds.
"""

from __future__ import annotations

import os
from typing import Any

from neuralsearch.api.service import SearchService


def build_service(
    dataset: str | None = None,
    model: str | None = None,
    device: str | None = None,
    include_graph: bool = True,
    include_rerank: bool = True,
) -> SearchService:
    """Load the corpus, encoders and indexes and return a warm service."""
    from neuralsearch.bench.pipeline import BenchmarkRunner

    dataset = dataset or os.environ.get("NEURALSEARCH_DATASET", "scifact")
    model = model or os.environ.get("NEURALSEARCH_MODEL", "bge-small-en-v1.5")
    device = device or os.environ.get("NEURALSEARCH_DEVICE", "auto")

    runner = BenchmarkRunner(dataset, model=model, device=device)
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
    )
