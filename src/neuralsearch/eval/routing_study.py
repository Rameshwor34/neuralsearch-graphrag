"""Held-out evaluation of routing policies between hybrid and graph retrieval.

Given, for every query, the hybrid and graph scores on one metric, their
latencies and the routing features, this module compares policies with
**k-fold cross-validation**: every threshold and every model weight is chosen
on the training folds and scored on the held-out fold, so no number is tuned on
the queries it reports. It answers three questions:

1. *Quality*: at its best training threshold, does a policy beat always-hybrid,
   always-graph and the fixed margin rule on held-out queries?
2. *Cost*: at each budget (share of queries sent to the graph), what metric
   does each policy reach? The area under that curve summarises it.
3. *Signals*: do retrieval-time signals beat query-text signals (the
   Adaptive-RAG family) at the same budget?

The oracle, which sends exactly the queries where the graph wins, bounds what
any router could reach.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np

from neuralsearch.hybrid.learned_router import (
    ALL_FEATURES,
    QUERY_ONLY,
    LogisticRouter,
    budget_threshold,
)

BUDGETS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
MARGIN_GRID = (0.0, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.2, 1.0)


@dataclass
class QueryRow:
    qid: str
    features: Mapping[str, float]
    hybrid: float  # metric of always-hybrid on this query
    graph: float  # metric of always-graph on this query
    hybrid_ms: float
    graph_ms: float

    @property
    def gain(self) -> float:
        return self.graph - self.hybrid


def folds(n: int, k: int = 5, seed: int = 42) -> list[list[int]]:
    """Shuffled, near-equal index folds."""
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return [order[i::k] for i in range(k)]


def outcome(rows: Sequence[QueryRow], route: Sequence[bool]) -> dict[str, float]:
    """Mean metric, routed share and mean latency of one routing decision per row."""
    n = max(len(rows), 1)
    metric = sum(r.graph if g else r.hybrid for r, g in zip(rows, route, strict=True)) / n
    latency = sum(r.graph_ms if g else r.hybrid_ms for r, g in zip(rows, route, strict=True)) / n
    return {
        "metric": round(metric, 6),
        "graph_share": round(sum(route) / n, 4),
        "mean_ms": round(latency, 3),
    }


def _margin_route(rows: Sequence[QueryRow], threshold: float) -> list[bool]:
    return [r.features["relative_margin"] < threshold for r in rows]


def _best_margin(rows: Sequence[QueryRow]) -> float:
    return max(MARGIN_GRID, key=lambda t: (outcome(rows, _margin_route(rows, t))["metric"], -t))


def _fit(rows: Sequence[QueryRow], names: Sequence[str], l2: float) -> LogisticRouter:
    model = LogisticRouter(features=tuple(names), l2=l2)
    return model.fit(
        [r.features for r in rows], [int(r.gain > 0) for r in rows], [r.gain for r in rows]
    )


def _best_cut(probabilities: np.ndarray, rows: Sequence[QueryRow]) -> float:
    """The probability cut that maximises the training metric."""
    cuts = sorted({float(p) for p in probabilities} | {1.1})
    return max(cuts, key=lambda c: (outcome(rows, list(probabilities >= c))["metric"], c))


def cross_validate(
    rows: Sequence[QueryRow],
    k: int = 5,
    seed: int = 42,
    l2: float = 1.0,
    fixed_margin: float = 0.02,
) -> dict[str, Any]:
    """Out-of-fold routing decisions for every policy, plus budget curves."""
    n = len(rows)
    policies = ["margin-fixed", "margin-tuned", "learned-query-only", "learned-retrieval"]
    route: dict[str, list[bool]] = {p: [False] * n for p in policies}
    scores: dict[str, list[float]] = {p: [0.0] * n for p in policies}
    curves: dict[str, dict[float, list[bool]]] = {
        p: {b: [False] * n for b in BUDGETS} for p in policies[1:]
    }
    chosen: dict[str, list[float]] = {"margin-tuned": [], "learned-query-only": []}
    chosen["learned-retrieval"] = []
    for test in folds(n, k, seed):
        test_set = set(test)
        train = [rows[i] for i in range(n) if i not in test_set]
        held = [rows[i] for i in test]

        for i, r in zip(test, held, strict=True):
            route["margin-fixed"][i] = r.features["relative_margin"] < fixed_margin
            scores["margin-fixed"][i] = -r.features["relative_margin"]
        cut = _best_margin(train)
        chosen["margin-tuned"].append(cut)
        train_margin = [-r.features["relative_margin"] for r in train]
        for i, r in zip(test, held, strict=True):
            route["margin-tuned"][i] = r.features["relative_margin"] < cut
            scores["margin-tuned"][i] = -r.features["relative_margin"]
        for budget in BUDGETS:
            t = budget_threshold(train_margin, budget)
            for i, r in zip(test, held, strict=True):
                curves["margin-tuned"][budget][i] = -r.features["relative_margin"] >= t

        for policy, names in (
            ("learned-query-only", QUERY_ONLY),
            ("learned-retrieval", ALL_FEATURES),
        ):
            model = _fit(train, names, l2)
            p_train = model.predict_proba([r.features for r in train])
            p_test = model.predict_proba([r.features for r in held])
            cut = _best_cut(p_train, train)
            chosen[policy].append(cut)
            for i, p in zip(test, p_test, strict=True):
                route[policy][i] = bool(p >= cut)
                scores[policy][i] = float(p)
            for budget in BUDGETS:
                t = budget_threshold(p_train, budget)
                for i, p in zip(test, p_test, strict=True):
                    curves[policy][budget][i] = bool(p >= t)

    results = {
        "always-hybrid": outcome(rows, [False] * n),
        "always-graph": outcome(rows, [True] * n),
        "oracle": outcome(rows, [r.gain > 0 for r in rows]),
    }
    for policy in policies:
        results[policy] = outcome(rows, route[policy])
        results[policy]["ranking_auc"] = round(ranking_auc(scores[policy], rows), 4)
    budget_curves = {
        policy: [{"budget": b, **outcome(rows, curves[policy][b])} for b in BUDGETS]
        for policy in curves
    }
    for policy, curve in budget_curves.items():
        results[policy]["curve_area"] = round(curve_area(curve), 6)
    return {
        "queries": n,
        "folds": k,
        "seed": seed,
        "graph_wins": sum(r.gain > 0 for r in rows),
        "graph_losses": sum(r.gain < 0 for r in rows),
        "policies": results,
        "budget_curves": budget_curves,
        "chosen_thresholds": {p: [round(c, 6) for c in v] for p, v in chosen.items()},
        "routes": {p: [rows[i].qid for i in range(n) if route[p][i]] for p in policies},
    }


def ranking_auc(scores: Sequence[float], rows: Sequence[QueryRow]) -> float:
    """How well a score ranks graph wins above graph losses (ties ignored), 0.5 is chance."""
    wins = [s for s, r in zip(scores, rows, strict=True) if r.gain > 0]
    losses = [s for s, r in zip(scores, rows, strict=True) if r.gain < 0]
    if not wins or not losses:
        return 0.5
    better = sum((w > lo) + 0.5 * (w == lo) for w in wins for lo in losses)
    return better / (len(wins) * len(losses))


def curve_area(curve: Sequence[Mapping[str, float]]) -> float:
    """Trapezoid area of metric over graph share, normalised by the share range."""
    points = sorted((p["graph_share"], p["metric"]) for p in curve)
    area = 0.0
    for (x0, y0), (x1, y1) in pairwise(points):
        area += (x1 - x0) * (y0 + y1) / 2
    span = points[-1][0] - points[0][0] if len(points) > 1 else 0.0
    return area / span if span > 0 else (points[0][1] if points else 0.0)


def transfer(
    train_rows: Sequence[QueryRow],
    test_rows: Sequence[QueryRow],
    l2: float = 1.0,
) -> dict[str, Any]:
    """Train on one dataset, choose the cut there, and route another."""
    out: dict[str, Any] = {
        "always-hybrid": outcome(test_rows, [False] * len(test_rows)),
        "oracle": outcome(test_rows, [r.gain > 0 for r in test_rows]),
    }
    margin = _best_margin(train_rows)
    out["margin-tuned"] = outcome(test_rows, _margin_route(test_rows, margin))
    for policy, names in (("learned-query-only", QUERY_ONLY), ("learned-retrieval", ALL_FEATURES)):
        model = _fit(train_rows, names, l2)
        cut = _best_cut(model.predict_proba([r.features for r in train_rows]), train_rows)
        p_test = model.predict_proba([r.features for r in test_rows])
        out[policy] = outcome(test_rows, list(p_test >= cut))
    return out


def per_query_metric(rows: Sequence[QueryRow], routed: set[str]) -> dict[str, float]:
    """Per-query values of a routing decision, for paired significance tests."""
    return {r.qid: (r.graph if r.qid in routed else r.hybrid) for r in rows}
