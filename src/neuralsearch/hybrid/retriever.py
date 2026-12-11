"""Hybrid retrieval: fuse a lexical and a dense retriever with RRF."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from neuralsearch.hybrid.rrf import reciprocal_rank_fusion, weighted_fusion
from neuralsearch.retrieval import Retriever


class HybridRetriever:
    """Reciprocal-rank fusion over two or more retrievers.

    Each component is searched to its own ``depth`` (default 100) before fusion,
    because the useful signal often sits below rank 10 of a single retriever.
    """

    name = "hybrid"

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        k_rrf: int = 60,
        depths: Sequence[int] | None = None,
        weights: Sequence[float] | None = None,
        fusion: str = "rrf",
        label: str | None = None,
    ) -> None:
        if not retrievers:
            raise ValueError("need at least one retriever")
        self.retrievers = list(retrievers)
        self.k_rrf = k_rrf
        self.depths = list(depths) if depths else [100] * len(self.retrievers)
        if len(self.depths) != len(self.retrievers):
            raise ValueError("depths must match the number of retrievers")
        self.weights = weights
        self.fusion = fusion
        if label:
            self.name = label

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        rankings = [
            retriever.search(query, k=depth)
            for retriever, depth in zip(self.retrievers, self.depths, strict=False)
        ]
        if self.fusion == "rrf":
            return reciprocal_rank_fusion(rankings, k=self.k_rrf, weights=self.weights, top_k=k)
        if self.fusion == "weighted":
            return weighted_fusion(rankings, weights=self.weights, top_k=k)
        raise ValueError(f"unknown fusion {self.fusion!r}")

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "hybrid-" + "+".join(r.name for r in self.retrievers),
            "fusion": self.fusion,
            "k_rrf": self.k_rrf,
            "depths": self.depths,
            "weights": self.weights,
            "components": [r.stats() for r in self.retrievers],
        }
