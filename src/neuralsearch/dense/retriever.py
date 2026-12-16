"""Dense retriever: encodes queries, searches a vector index, maps ids to docs."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from neuralsearch.cache import TTLCache
from neuralsearch.dense.backends import VectorIndex, make_index
from neuralsearch.dense.encoder import Encoder


class DenseRetriever:
    """One encoder plus one vector index over a fixed corpus."""

    name = "dense"

    def __init__(
        self,
        encoder: Encoder,
        corpus_ids: Sequence[str],
        vectors: np.ndarray,
        index_kind: str = "flat",
        label: str | None = None,
        encoder_name: str | None = None,
        **index_kwargs: Any,
    ) -> None:
        self.encoder = encoder
        self.corpus_ids = list(corpus_ids)
        self.encoder_name = encoder_name or encoder.name
        self.index: VectorIndex = make_index(index_kind, dim=vectors.shape[1], **index_kwargs)
        self.index.build(vectors)
        self._index_kind = index_kind
        self._index_kwargs = index_kwargs
        # Recent query vectors (a query always encodes the same way).
        self._cache: TTLCache[np.ndarray] = TTLCache(maxsize=4096)
        # Positions of removed documents. They stay in the index until
        # ``compact`` rebuilds it; searches skip them.
        self.dead: set[int] = set()
        self._positions: dict[str, list[int]] | None = None
        if label:
            self.name = label

    def _position_map(self) -> dict[str, list[int]]:
        if self._positions is None:
            positions: dict[str, list[int]] = {}
            for i, doc_id in enumerate(self.corpus_ids):
                positions.setdefault(doc_id, []).append(i)
            self._positions = positions
        return self._positions

    def add(self, doc_ids: Sequence[str], vectors: np.ndarray) -> None:
        """Append documents with precomputed vectors.

        An id that is already indexed is replaced: its old vector is marked
        dead first, so the id never appears twice in results.
        """
        ids = list(doc_ids)
        if len(ids) != len(vectors):
            raise ValueError(f"{len(ids)} ids for {len(vectors)} vectors")
        if not ids:
            return
        self.remove(ids)
        positions = self._position_map()
        start = len(self.corpus_ids)
        # Ids first: a reader that sees the larger index must be able to map
        # every position it returns. (Callers also hold a write lock.)
        self.corpus_ids.extend(ids)
        for offset, doc_id in enumerate(ids):
            positions.setdefault(doc_id, []).append(start + offset)
        self.index.add(vectors)

    def remove(self, doc_ids: Sequence[str]) -> int:
        """Mark documents as removed; returns how many vectors were dropped."""
        positions = self._position_map()
        removed = 0
        for doc_id in doc_ids:
            for position in positions.pop(doc_id, []):
                self.dead.add(position)
                removed += 1
        return removed

    def compact(self) -> int:
        """Rebuild the index without removed vectors; returns vectors dropped."""
        if not self.dead or self.index.vectors is None:
            return 0
        keep = [i for i in range(len(self.corpus_ids)) if i not in self.dead]
        vectors = self.index.vectors[keep]
        index = make_index(self._index_kind, dim=self.index.dim, **self._index_kwargs)
        index.build(vectors)
        dropped = len(self.dead)
        self.corpus_ids = [self.corpus_ids[i] for i in keep]
        self.index = index
        self.dead = set()
        self._positions = None
        return dropped

    def _encode(self, query: str) -> np.ndarray:
        cached = self._cache.get(query)
        if cached is None:
            cached = self.encoder.encode_query(query)
            self._cache.put(query, cached)
        return cached

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        return self.search_vector(self._encode(query), k=k)

    def search_vector(self, vector: np.ndarray, k: int = 100) -> list[tuple[str, float]]:
        """Search with a precomputed query vector (skips encoding)."""
        dead = self.dead
        ids, scores = self.index.search(vector, k=k + len(dead))
        hits = [
            (self.corpus_ids[i], float(score))
            for i, score in zip(ids, scores, strict=False)
            if i >= 0 and i not in dead
        ]
        return hits[:k]

    def stats(self) -> dict[str, Any]:
        stats = self.index.stats()
        stats.update(
            {
                "encoder": self.encoder_name,
                "device": self.encoder.device,
                "fp16": self.encoder.fp16,
                "size_bytes": self.index.size_bytes,
                "removed_vectors": len(self.dead),
            }
        )
        return stats

    def search_timed(self, query: str, k: int = 100) -> tuple[list[tuple[str, float]], float]:
        """Search and report latency split by encode vs index."""
        start = time.perf_counter()
        hits = self.search(query, k)
        return hits, (time.perf_counter() - start) * 1000.0
