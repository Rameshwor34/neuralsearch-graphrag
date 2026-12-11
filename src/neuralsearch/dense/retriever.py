"""Dense retriever: encodes queries, searches a vector index, maps ids to docs."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np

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
        self._cache: dict[str, np.ndarray] = {}
        if label:
            self.name = label

    def _encode(self, query: str) -> np.ndarray:
        cached = self._cache.get(query)
        if cached is None:
            cached = self.encoder.encode_query(query)
            if len(self._cache) < 4096:
                self._cache[query] = cached
        return cached

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        vector = self._encode(query)
        ids, scores = self.index.search(vector, k=k)
        return [(self.corpus_ids[i], float(score)) for i, score in zip(ids, scores, strict=False)]

    def search_vector(self, vector: np.ndarray, k: int = 100) -> list[tuple[str, float]]:
        """Search with a precomputed query vector (skips encoding)."""
        ids, scores = self.index.search(vector, k=k)
        return [(self.corpus_ids[i], float(score)) for i, score in zip(ids, scores, strict=False)]

    def stats(self) -> dict[str, Any]:
        stats = self.index.stats()
        stats.update(
            {
                "encoder": self.encoder_name,
                "device": self.encoder.device,
                "fp16": self.encoder.fp16,
                "size_bytes": self.index.size_bytes,
            }
        )
        return stats

    def search_timed(self, query: str, k: int = 100) -> tuple[list[tuple[str, float]], float]:
        """Search and report latency split by encode vs index."""
        start = time.perf_counter()
        hits = self.search(query, k)
        return hits, (time.perf_counter() - start) * 1000.0
