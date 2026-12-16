"""BM25 behind the common retriever interface."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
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
        self.last_update_s = 0.0
        self._label = label
        if label:
            self.name = label

    def rebuild(self, doc_ids: Sequence[str], texts: Sequence[str]) -> None:
        """Rebuild over a new collection and swap it in (readers keep working)."""
        start = time.perf_counter()
        index = BM25Index(self.config).build(doc_ids, texts)
        self.build_time_s = time.perf_counter() - start
        self.index = index

    def update(
        self,
        removed: Mapping[str, str],
        added: Mapping[str, str],
        everything: Callable[[], tuple[Sequence[str], Sequence[str]]],
    ) -> str:
        """Apply a change in place; returns ``"incremental"`` or ``"rebuild"``.

        ``removed`` and ``added`` map passage ids to texts (the removed texts are
        the ones that were indexed). When the index cannot apply the change in
        place, for example because a removed text no longer matches, the index
        is rebuilt from ``everything()``, which returns the full collection.
        """
        start = time.perf_counter()
        try:
            self.index.remove(list(removed), list(removed.values()))
            self.index.add(list(added), list(added.values()))
            how = "incremental"
        except ValueError:
            ids, texts = everything()
            self.index = BM25Index(self.config).build(ids, texts)
            how = "rebuild"
        self.last_update_s = time.perf_counter() - start
        return how

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        return self.index.search(query, top_k=k)

    def stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = dict(self.index.stats())
        stats.update(
            {
                "backend": "bm25",
                "build_time_s": round(self.build_time_s, 3),
                "last_update_s": round(self.last_update_s, 4),
                "size_bytes": self.index.index_size_bytes,
            }
        )
        return stats
