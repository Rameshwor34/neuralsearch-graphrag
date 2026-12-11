"""Rerank retriever: cheap first stage, cross-encoder second stage."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from neuralsearch.rerank.cross_encoder import CrossEncoderReranker
from neuralsearch.retrieval import Retriever


class RerankRetriever:
    """Retrieve ``depth`` candidates, then reorder them with a cross-encoder.

    ``blend`` keeps part of the first-stage score (0.0 = pure cross-encoder
    order), which occasionally helps when the reranker is unsure.
    """

    name = "hybrid-rerank"

    def __init__(
        self,
        base: Retriever,
        reranker: CrossEncoderReranker,
        texts: Mapping[str, str],
        depth: int = 50,
        blend: float = 0.0,
        label: str | None = None,
    ) -> None:
        self.base = base
        self.reranker = reranker
        self.texts = texts
        self.depth = depth
        self.blend = blend
        if label:
            self.name = label

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        candidates = self.base.search(query, k=self.depth)
        if not candidates:
            return []
        passages = [self.texts.get(doc_id, "") for doc_id, _ in candidates]
        scores = self.reranker.score(query, passages)
        fused: list[tuple[str, float]] = []
        for idx, (doc_id, first_stage) in enumerate(candidates):
            score = scores[idx]
            if self.blend > 0.0:
                score = score + self.blend * float(first_stage)
            fused.append((doc_id, float(score)))
        fused.sort(key=lambda kv: -kv[1])
        return fused[:k]

    def stats(self) -> dict[str, Any]:
        stats = dict(self.base.stats())
        stats.update(self.reranker.stats())
        stats.update({"backend": f"{stats.get('backend', 'base')}+rerank", "depth": self.depth})
        return stats
