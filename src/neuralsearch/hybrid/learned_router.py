"""A learned, cost-aware router between hybrid retrieval and graph expansion.

The margin router (:mod:`neuralsearch.hybrid.router`) uses one hand-set
threshold. This module learns the decision from data instead, and makes the
price of the graph walk part of it.

**What it predicts.** For each query a small logistic model estimates
``p = P(graph beats hybrid on this query)``, using signals that exist only
*after* the hybrid seed search: how flat the seed scores are, whether the top
seeds share entities in the graph, and how many query entities the top seeds
already cover. Adaptive-RAG (Jeong et al., NAACL 2024) routes on the query text
alone; :data:`QUERY_ONLY` keeps that family of features as a baseline, so the
two can be compared on the same folds.

**How cost enters.** The router sends a query to the graph when
``p * gain >= cost_weight * extra_cost``, with ``gain`` the mean improvement of
the graph on the queries where it wins in training and ``extra_cost`` the extra
latency of the graph walk relative to hybrid. Sweeping ``cost_weight`` traces a
quality-against-cost curve; :func:`budget_threshold` picks the probability cut
that routes a given share of queries, which is how a latency budget is met.

The model is plain numpy logistic regression with L2, standardised features
and a fixed seed, so it trains in milliseconds and its weights fit in a small
JSON file.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from neuralsearch.hybrid.router import QUESTION_WORDS, GraphExpander, query_features
from neuralsearch.retrieval import Retriever

# Query-text features only: the family a query-complexity classifier uses.
QUERY_ONLY = (
    "tokens",
    "is_question",
    "entities",
    *(f"qw_{word}" for word in sorted(QUESTION_WORDS)),
)
# Signals from the hybrid seed list and the graph, available after one search.
RETRIEVAL = (
    "relative_margin",
    "gap_at_5",
    "flatness_10",
    "seed_link_rate",
    "query_entity_coverage",
    "seed_entities",
)
ALL_FEATURES = QUERY_ONLY + RETRIEVAL


def _seed_scores(seeds: Sequence[tuple[str, float]], n: int) -> list[float]:
    return [float(score) for _, score in seeds[:n]]


def routing_features(
    query: str,
    seeds: Sequence[tuple[str, float]],
    graph_obj: Any = None,
    extractor: Any = None,
) -> dict[str, float]:
    """Every feature in :data:`ALL_FEATURES` as a float.

    ``graph_obj`` is the :class:`EntityPassageGraph`; without it the graph
    features are zero. ``extractor`` defaults to the graph's own.
    """
    extractor = extractor if extractor is not None else getattr(graph_obj, "extractor", None)
    base = query_features(query, seeds, extractor=extractor)
    out: dict[str, float] = {
        "tokens": float(base["tokens"]),
        "is_question": float(base["is_question"]),
        "entities": float(base.get("entities", 0)),
        "relative_margin": float(base["relative_margin"]),
    }
    for word in sorted(QUESTION_WORDS):
        out[f"qw_{word}"] = float(base["question_word"] == word)

    scores = _seed_scores(seeds, 10)
    top1 = scores[0] if scores else 0.0
    if len(scores) >= 5 and abs(top1) > 1e-12:
        out["gap_at_5"] = max(0.0, (top1 - scores[4]) / abs(top1))
    else:
        out["gap_at_5"] = 1.0
    if len(scores) >= 2 and abs(top1) > 1e-12:
        out["flatness_10"] = float(np.mean(scores) / top1)
    else:
        out["flatness_10"] = 0.0

    out["seed_link_rate"] = 0.0
    out["query_entity_coverage"] = 1.0
    out["seed_entities"] = 0.0
    if graph_obj is not None:
        top = [doc_id for doc_id, _ in seeds[:10]]
        entity_sets = [set(graph_obj.entities_for(doc_id)) for doc_id in top]
        pairs = linked = 0
        for i in range(len(entity_sets)):
            for j in range(i + 1, len(entity_sets)):
                pairs += 1
                linked += bool(entity_sets[i] & entity_sets[j])
        out["seed_link_rate"] = linked / pairs if pairs else 0.0
        out["seed_entities"] = math.log1p(
            float(np.mean([len(s) for s in entity_sets[:5]])) if entity_sets else 0.0
        )
        if extractor is not None:
            wanted = {str(e).lower() for e in extractor.extract(query)}
            if wanted:
                covered = set().union(*entity_sets[:5]) if entity_sets else set()
                covered_lower = {str(e).lower() for e in covered}
                out["query_entity_coverage"] = len(wanted & covered_lower) / len(wanted)
    return out


def matrix(rows: Sequence[Mapping[str, float]], names: Sequence[str]) -> np.ndarray:
    return np.array([[float(row.get(name, 0.0)) for name in names] for row in rows], dtype=float)


@dataclass
class LogisticRouter:
    """L2-regularised logistic regression on standardised features."""

    features: tuple[str, ...] = ALL_FEATURES
    l2: float = 1.0
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    bias: float = 0.0
    mean: np.ndarray = field(default_factory=lambda: np.zeros(0))
    scale: np.ndarray = field(default_factory=lambda: np.ones(0))
    gain: float = 0.0  # mean graph improvement on the queries where it won

    def fit(
        self,
        rows: Sequence[Mapping[str, float]],
        labels: Sequence[int],
        gains: Sequence[float] | None = None,
        iterations: int = 500,
        lr: float = 0.5,
    ) -> LogisticRouter:
        x = matrix(rows, self.features)
        y = np.asarray(labels, dtype=float)
        self.mean = x.mean(axis=0) if len(x) else np.zeros(len(self.features))
        std = x.std(axis=0) if len(x) else np.ones(len(self.features))
        self.scale = np.where(std > 1e-12, std, 1.0)
        z = (x - self.mean) / self.scale
        w = np.zeros(z.shape[1])
        positive = float(y.mean()) if len(y) else 0.5
        positive = min(max(positive, 1e-3), 1 - 1e-3)
        b = math.log(positive / (1 - positive))
        n = max(len(y), 1)
        for _ in range(iterations):  # full-batch gradient descent, convex
            p = 1.0 / (1.0 + np.exp(-(z @ w + b)))
            grad_w = z.T @ (p - y) / n + self.l2 * w / n
            grad_b = float(np.mean(p - y)) if len(y) else 0.0
            w -= lr * grad_w
            b -= lr * grad_b
        self.weights, self.bias = w, b
        if gains is not None:
            won = [g for g, label in zip(gains, labels, strict=False) if label]
            self.gain = float(np.mean(won)) if won else 0.0
        return self

    def predict_proba(self, rows: Sequence[Mapping[str, float]]) -> np.ndarray:
        if not len(self.weights):
            raise RuntimeError("the router has not been fitted")
        z = (matrix(rows, self.features) - self.mean) / self.scale
        return 1.0 / (1.0 + np.exp(-(z @ self.weights + self.bias)))

    def as_dict(self) -> dict[str, Any]:
        return {
            "features": list(self.features),
            "l2": self.l2,
            "weights": [round(float(v), 8) for v in self.weights],
            "bias": round(float(self.bias), 8),
            "mean": [round(float(v), 8) for v in self.mean],
            "scale": [round(float(v), 8) for v in self.scale],
            "gain": round(self.gain, 8),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LogisticRouter:
        return cls(
            features=tuple(data["features"]),
            l2=float(data.get("l2", 1.0)),
            weights=np.asarray(data["weights"], dtype=float),
            bias=float(data["bias"]),
            mean=np.asarray(data["mean"], dtype=float),
            scale=np.asarray(data["scale"], dtype=float),
            gain=float(data.get("gain", 0.0)),
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LogisticRouter:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def cost_threshold(gain: float, extra_cost: float, cost_weight: float) -> float:
    """Probability above which the graph's expected gain pays for its cost."""
    if gain <= 0:
        return 1.0 + 1e-9  # never route: the graph never helped in training
    return min(1.0 + 1e-9, cost_weight * extra_cost / gain)


def budget_threshold(probabilities: Iterable[float], share: float) -> float:
    """The cut that sends the ``share`` of queries with the highest ``p`` to the graph."""
    ordered = sorted((float(p) for p in probabilities), reverse=True)
    if share <= 0 or not ordered:
        return 1.0 + 1e-9
    if share >= 1:
        return float("-inf")
    count = min(len(ordered), max(1, round(share * len(ordered))))
    return ordered[count - 1]


class LearnedRouterRetriever:
    """Search hybrid seeds once and expand through the graph when the model says so."""

    name = "router-learned"

    def __init__(
        self,
        base: Retriever,
        graph: GraphExpander,
        model: LogisticRouter,
        threshold: float = 0.5,
        graph_obj: Any = None,
        label: str | None = None,
    ) -> None:
        self.base = base
        self.graph = graph
        self.model = model
        self.threshold = float(threshold)
        self.graph_obj = graph_obj if graph_obj is not None else getattr(graph, "graph_obj", None)
        self.routed = 0
        if label:
            self.name = label

    def probability(self, query: str, seeds: Sequence[tuple[str, float]]) -> float:
        row = routing_features(query, seeds, self.graph_obj)
        return float(self.model.predict_proba([row])[0])

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        seeds = self.base.search(query, k=max(self.graph.seed_k, k))
        if self.probability(query, seeds) >= self.threshold:
            self.routed += 1
            return self.graph.expand(list(seeds), k=k, query=query)
        return list(seeds[:k])

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "query-router",
            "policy": "learned-logistic",
            "threshold": self.threshold,
            "features": list(self.model.features),
            "base": self.base.stats(),
            "graph": self.graph.stats(),
        }
