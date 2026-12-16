"""Query-type routing between hybrid retrieval and graph expansion.

The graph walk costs roughly an order of magnitude more than hybrid search on
single-hop corpora, yet it only changes the top-10 ranking when the hybrid seed
order is close to tied. The router therefore pays for graph expansion only when
the top-2 hybrid scores are within ``margin_threshold`` of the top score; a clear
winner is returned from the hybrid ranking unchanged.

The seed search happens once. When the router chooses graph mode it hands those
same seeds to :meth:`GraphRetriever.expand`, so the base retriever is not called
twice.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from neuralsearch.lexical.tokenizer import tokenize
from neuralsearch.retrieval import Retriever

QUESTION_WORDS = frozenset({"who", "what", "when", "where", "which", "why", "how"})


class GraphExpander(Protocol):
    """The part of ``GraphRetriever`` the router uses."""

    seed_k: int

    def expand(
        self, seeds: list[tuple[str, float]], k: int = 100, query: str | None = None
    ) -> list[tuple[str, float]]:
        """Fuse a seed ranking with graph expansion."""
        ...

    def stats(self) -> dict[str, Any]:
        """Graph retriever metadata."""
        ...


def query_features(
    query: str,
    seeds: Sequence[tuple[str, float]],
    extractor: Any = None,
) -> dict[str, Any]:
    """Cheap routing features computed from the query and its hybrid seeds.

    ``relative_margin`` is ``(s1 - s2) / |s1|`` for the top two seed scores. It is
    ``1.0`` when fewer than two seeds were returned, which keeps the route on
    hybrid for empty or single-hit results. ``extractor`` is optional; when
    supplied, ``entities`` is the number of extracted query entities.
    """
    words = tokenize(query)
    first = words[0] if words else ""
    question_word = first if first in QUESTION_WORDS else ""
    top1 = float(seeds[0][1]) if seeds else 0.0
    top2 = float(seeds[1][1]) if len(seeds) > 1 else 0.0
    if len(seeds) < 2:
        relative_margin = 1.0
    elif abs(top1) > 1e-12:
        relative_margin = max(0.0, (top1 - top2) / abs(top1))
    else:
        relative_margin = 0.0
    features: dict[str, Any] = {
        "tokens": len(words),
        "question_word": question_word,
        "is_question": bool(question_word) or query.rstrip().endswith("?"),
        "top1": top1,
        "top2": top2,
        "relative_margin": relative_margin,
    }
    if extractor is not None:
        features["entities"] = len(extractor.extract(query))
    return features


class RouterRetriever:
    """Search hybrid seeds and expand through the graph only on near-ties."""

    name = "router"

    def __init__(
        self,
        base: Retriever,
        graph: GraphExpander,
        margin_threshold: float = 0.02,
        label: str | None = None,
    ) -> None:
        if margin_threshold < 0.0:
            raise ValueError("margin_threshold must be non-negative")
        self.base = base
        self.graph = graph
        self.margin_threshold = float(margin_threshold)
        if label:
            self.name = label

    def decision(self, query: str, seeds: Sequence[tuple[str, float]]) -> dict[str, Any]:
        """Return the routing features and the chosen branch."""
        features = query_features(query, seeds)
        choose_graph = bool(features["relative_margin"] < self.margin_threshold)
        features["route"] = "graph" if choose_graph else "hybrid"
        return features

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        seeds = self.base.search(query, k=max(self.graph.seed_k, k))
        features = query_features(query, seeds)
        if features["relative_margin"] < self.margin_threshold:
            return self.graph.expand(seeds, k=k, query=query)
        return seeds[:k]

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "query-router",
            "policy": "relative-margin",
            "margin_threshold": self.margin_threshold,
            "base": self.base.stats(),
            "graph": self.graph.stats(),
        }
