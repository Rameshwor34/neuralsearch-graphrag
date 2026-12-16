"""BM25 behind the common retriever interface."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from neuralsearch.lexical.bm25 import BM25Config, BM25Index


class BM25Retriever:
    """Okapi BM25 over a document collection, with build-time accounting."""

    name = "bm25"

    def __init__(
        self,
        doc_ids: Sequence[str],
        texts: Sequence[str],
        config: BM25Config | None = None,
        label: str | None = None,
    ) -> None:
        self.config = config or BM25Config()
        start = time.perf_counter()
        self.index = BM25Index(self.config).build(doc_ids, texts)
        self.build_time_s = time.perf_counter() - start
        self._label = label
        if label:
            self.name = label

    def rebuild(self, doc_ids: Sequence[str], texts: Sequence[str]) -> None:
        """Rebuild over a new collection and swap it in (readers keep working)."""
        start = time.perf_counter()
        index = BM25Index(self.config).build(doc_ids, texts)
        self.build_time_s = time.perf_counter() - start
        self.index = index

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        return self.index.search(query, top_k=k)

    def stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = dict(self.index.stats())
        stats.update(
            {
                "backend": "bm25",
                "build_time_s": round(self.build_time_s, 3),
                "size_bytes": self.index.index_size_bytes,
            }
        )
        return stats
