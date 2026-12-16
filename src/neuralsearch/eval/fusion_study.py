"""Query-adaptive fusion of lexical and dense rankings, studied on held-out folds.

Plain RRF gives BM25 and the dense retriever equal say on every query. Where one
side is much stronger, as dense is on FiQA, that costs points. This module
looks at two fixes and measures both with k-fold cross-validation:

* **tuned weight**: one dense weight ``alpha`` per dataset, chosen on the
  training folds, for RRF and for a convex combination of min-max normalised
  scores;
* **query-adaptive weight**: ``alpha`` chosen per query by a ridge model that
  predicts, from cheap signals of the two rankings (how sure each side is, how
  much they agree, how long the query is), the metric each ``alpha`` would
  reach, and takes the best. The model is trained on the training folds only.

The per-query oracle (best ``alpha`` with hindsight) bounds what any weighting
could reach.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from neuralsearch.eval.metrics import ndcg_at_k, recall_at_k
from neuralsearch.eval.routing_study import folds
from neuralsearch.hybrid.rrf import reciprocal_rank_fusion, weighted_fusion

ALPHAS = tuple(round(i / 10, 1) for i in range(11))
FUSION_FEATURES = (
    "lex_margin",
    "dense_margin",
    "lex_top1",
    "dense_top1",
    "overlap_10",
    "top1_agree",
    "tokens",
)

Ranking = Sequence[tuple[str, float]]


def fuse(lexical: Ranking, dense: Ranking, alpha: float, method: str, k: int = 100) -> list:
    """Fuse with dense weight ``alpha`` (0 is lexical only, 1 is dense only)."""
    weights = [1.0 - alpha, alpha]
    if method == "rrf":
        return reciprocal_rank_fusion([lexical, dense], k=60, weights=weights, top_k=k)
    if method == "cc":
        return weighted_fusion([lexical, dense], weights=weights, top_k=k)
    raise ValueError(f"unknown fusion method {method!r}")


def _margin(ranking: Ranking) -> float:
    if len(ranking) < 2 or abs(ranking[0][1]) < 1e-12:
        return 0.0
    return max(0.0, (ranking[0][1] - ranking[1][1]) / abs(ranking[0][1]))


def fusion_features(query: str, lexical: Ranking, dense: Ranking) -> dict[str, float]:
    top_lex = [d for d, _ in lexical[:10]]
    top_dense = [d for d, _ in dense[:10]]
    union = set(top_lex) | set(top_dense)
    return {
        "lex_margin": _margin(lexical),
        "dense_margin": _margin(dense),
        "lex_top1": float(lexical[0][1]) if lexical else 0.0,
        "dense_top1": float(dense[0][1]) if dense else 0.0,
        "overlap_10": len(set(top_lex) & set(top_dense)) / len(union) if union else 0.0,
        "top1_agree": float(bool(top_lex and top_dense and top_lex[0] == top_dense[0])),
        "tokens": float(len(query.split())),
    }


def score(ranking: Ranking, qrel: Mapping[str, int], metric: str) -> float:
    scores = {doc_id: float(s) for doc_id, s in ranking}
    name, _, cut = metric.partition("@")
    if name == "nDCG":
        return ndcg_at_k(scores, qrel, int(cut))
    if name == "Recall":
        return recall_at_k(scores, qrel, int(cut))
    raise ValueError(f"unsupported metric {metric!r}")


@dataclass
class FusionTable:
    """Per-query metric for every alpha, for one fusion method."""

    qids: list[str]
    values: np.ndarray  # queries x alphas
    features: list[dict[str, float]] = field(default_factory=list)


def build_table(
    queries: Mapping[str, str],
    lexical: Mapping[str, Ranking],
    dense: Mapping[str, Ranking],
    qrels: Mapping[str, Mapping[str, int]],
    method: str,
    metric: str = "nDCG@10",
) -> FusionTable:
    qids = [q for q in queries if q in qrels and any(v > 0 for v in qrels[q].values())]
    values = np.zeros((len(qids), len(ALPHAS)))
    features = []
    for i, qid in enumerate(qids):
        lex, den = lexical.get(qid, []), dense.get(qid, [])
        features.append(fusion_features(queries[qid], lex, den))
        for j, alpha in enumerate(ALPHAS):
            values[i, j] = score(fuse(lex, den, alpha, method), qrels[qid], metric)
    return FusionTable(qids, values, features)


Features = Sequence[Mapping[str, float]]
RidgeModel = tuple[np.ndarray, np.ndarray, np.ndarray]


def _design(
    features: Features,
    mean: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> RidgeModel:
    x = np.array([[f[name] for name in FUSION_FEATURES] for f in features], dtype=float)
    if mean is None or scale is None:
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        scale = np.where(std > 1e-12, std, 1.0)
    z = (x - mean) / scale
    return np.hstack([z, np.ones((len(z), 1))]), mean, scale


def fit_ridge(features: Features, values: np.ndarray, l2: float = 10.0) -> RidgeModel:
    """Multi-output ridge: one linear predictor of the metric per alpha."""
    x, mean, scale = _design(features)
    eye = np.eye(x.shape[1])
    eye[-1, -1] = 0.0  # do not shrink the intercept
    weights = np.linalg.solve(x.T @ x + l2 * eye, x.T @ values)
    return weights, mean, scale


def predict_alpha_index(model: RidgeModel, features: Features) -> np.ndarray:
    weights, mean, scale = model
    x, _, _ = _design(features, mean, scale)
    return np.argmax(x @ weights, axis=1)


def cross_validate(table: FusionTable, k: int = 5, seed: int = 42, l2: float = 10.0) -> dict:
    """Out-of-fold metric of fixed, tuned, adaptive and oracle weighting."""
    n = len(table.qids)
    v = table.values
    equal = ALPHAS.index(0.5)
    tuned_pick = np.zeros(n, dtype=int)
    adaptive_pick = np.zeros(n, dtype=int)
    chosen = []
    for test in folds(n, k, seed):
        test_idx = np.array(test, dtype=int)
        train_idx = np.setdiff1d(np.arange(n), test_idx)
        best = int(np.argmax(v[train_idx].mean(axis=0)))
        chosen.append(ALPHAS[best])
        tuned_pick[test_idx] = best
        model = fit_ridge([table.features[i] for i in train_idx], v[train_idx], l2)
        adaptive_pick[test_idx] = predict_alpha_index(model, [table.features[i] for i in test_idx])
    rows = np.arange(n)
    per_query = {
        "equal": v[:, equal],
        "lexical-only": v[:, 0],
        "dense-only": v[:, -1],
        "tuned": v[rows, tuned_pick],
        "adaptive": v[rows, adaptive_pick],
        "oracle": v.max(axis=1),
    }
    return {
        "queries": n,
        "folds": k,
        "means": {name: round(float(vals.mean()), 6) for name, vals in per_query.items()},
        "tuned_alphas": chosen,
        "adaptive_alpha_mean": round(float(np.mean([ALPHAS[i] for i in adaptive_pick])), 4),
        "alpha_curve": {str(a): round(float(v[:, j].mean()), 6) for j, a in enumerate(ALPHAS)},
        "per_query": {
            name: dict(zip(table.qids, map(float, vals), strict=True))
            for name, vals in per_query.items()
        },
    }


def summary(result: Mapping[str, Any]) -> dict[str, Any]:
    """The result without per-query values, for printing."""
    return {key: value for key, value in result.items() if key != "per_query"}
