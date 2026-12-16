"""Learned, cost-aware routing and its held-out study, on synthetic queries."""

from __future__ import annotations

import random

import numpy as np
import pytest

from neuralsearch.eval import routing_study as rs
from neuralsearch.hybrid.learned_router import (
    ALL_FEATURES,
    QUERY_ONLY,
    LearnedRouterRetriever,
    LogisticRouter,
    budget_threshold,
    cost_threshold,
    routing_features,
)


class FakeExtractor:
    def extract(self, text: str) -> list[str]:
        return [word for word in text.split() if word[:1].isupper()]


class FakeGraph:
    extractor = FakeExtractor()

    def __init__(self, entities: dict[str, list[str]]) -> None:
        self.entities = entities

    def entities_for(self, doc_id: str) -> list[str]:
        return self.entities.get(doc_id, [])


def test_features_cover_every_name_and_read_the_graph():
    graph = FakeGraph({"a": ["Ada", "Byron"], "b": ["Byron"], "c": ["Paris"]})
    seeds = [("a", 1.0), ("b", 0.99), ("c", 0.5), ("d", 0.4), ("e", 0.3)]
    row = routing_features("Who was the father of Ada ?", seeds, graph)
    assert set(ALL_FEATURES) <= set(row)
    assert row["qw_who"] == 1.0 and row["is_question"] == 1.0
    assert row["relative_margin"] == pytest.approx(0.01)
    assert row["gap_at_5"] == pytest.approx(0.7)
    assert row["seed_link_rate"] == pytest.approx(1 / 10)  # only a-b share an entity
    assert row["query_entity_coverage"] == 0.5  # "Ada" is covered, "Who" is not
    bare = routing_features("plain words", [("a", 1.0)])
    assert bare["seed_link_rate"] == 0.0 and bare["gap_at_5"] == 1.0


def _synthetic(n: int = 300, seed: int = 0) -> list[rs.QueryRow]:
    """Graph wins exactly when seeds are linked; query text carries no signal."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        link = rng.random()
        wins = link > 0.6
        features = {name: rng.random() for name in ALL_FEATURES}
        features["seed_link_rate"] = link
        features["relative_margin"] = rng.random() * 0.1
        hybrid = rng.random() * 0.5
        graph = hybrid + (0.3 if wins else -0.2)
        rows.append(rs.QueryRow(f"q{i}", features, hybrid, graph, 10.0, 60.0))
    return rows


def test_logistic_router_learns_and_round_trips(tmp_path):
    rows = _synthetic()
    model = LogisticRouter().fit(
        [r.features for r in rows], [int(r.gain > 0) for r in rows], [r.gain for r in rows]
    )
    p = model.predict_proba([r.features for r in rows])
    wins = np.array([r.gain > 0 for r in rows])
    assert p[wins].mean() > 0.7 > 0.3 > p[~wins].mean()
    assert model.gain == pytest.approx(0.3)
    path = tmp_path / "router.json"
    model.save(path)
    again = LogisticRouter.load(path)
    assert np.allclose(again.predict_proba([rows[0].features]), p[:1])
    with pytest.raises(RuntimeError):
        LogisticRouter().predict_proba([rows[0].features])


def test_thresholds():
    assert budget_threshold([0.9, 0.1, 0.5, 0.7], 0.5) == 0.7
    assert budget_threshold([0.9], 0.0) > 1.0
    assert cost_threshold(gain=0.2, extra_cost=1.0, cost_weight=0.1) == pytest.approx(0.5)
    assert cost_threshold(gain=0.0, extra_cost=1.0, cost_weight=0.1) > 1.0


def test_cross_validation_finds_the_retrieval_signal():
    study = rs.cross_validate(_synthetic())
    p = study["policies"]
    assert p["oracle"]["metric"] >= p["learned-retrieval"]["metric"]
    assert p["learned-retrieval"]["metric"] > p["always-hybrid"]["metric"]
    assert p["learned-retrieval"]["metric"] > p["always-graph"]["metric"]
    assert p["learned-retrieval"]["metric"] > p["learned-query-only"]["metric"]
    assert p["learned-retrieval"]["ranking_auc"] > 0.9
    assert 0.4 < p["learned-query-only"]["ranking_auc"] < 0.65
    curve = study["budget_curves"]["learned-retrieval"]
    assert curve[0]["graph_share"] == 0.0 and curve[-1]["graph_share"] == 1.0
    assert len(study["chosen_thresholds"]["margin-tuned"]) == 5
    assert set(study["routes"]["learned-retrieval"]) <= {r.qid for r in _synthetic()}


def test_transfer_and_helpers():
    out = rs.transfer(_synthetic(seed=1), _synthetic(seed=2))
    assert out["learned-retrieval"]["metric"] > out["always-hybrid"]["metric"]
    rows = _synthetic(4)
    values = rs.per_query_metric(rows, {"q0"})
    assert values["q0"] == rows[0].graph and values["q1"] == rows[1].hybrid
    assert rs.curve_area([{"graph_share": 0, "metric": 1}, {"graph_share": 1, "metric": 3}]) == 2
    assert sorted(i for fold in rs.folds(10, 3) for i in fold) == list(range(10))
    assert rs.ranking_auc([1.0, 0.0], rows[:2]) in (0.0, 0.5, 1.0)


class FakeRetriever:
    def __init__(self, hits: list[tuple[str, float]]) -> None:
        self.hits = hits

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        return self.hits[:k]

    def stats(self) -> dict:
        return {}


class FakeExpander:
    seed_k = 5
    graph_obj = FakeGraph({})

    def expand(self, seeds, k=100, query=None):
        return [("graph", 9.0)]

    def stats(self) -> dict:
        return {}


def test_learned_router_retriever_routes_on_the_cut():
    model = LogisticRouter(features=QUERY_ONLY).fit([{"tokens": 1.0}, {"tokens": 9.0}], [0, 1])
    base = FakeRetriever([("a", 1.0), ("b", 0.5)])
    always = LearnedRouterRetriever(base, FakeExpander(), model, threshold=0.0)
    never = LearnedRouterRetriever(base, FakeExpander(), model, threshold=1.1, label="x")
    assert always.search("q", k=2) == [("graph", 9.0)] and always.routed == 1
    assert never.search("q", k=1) == [("a", 1.0)] and never.name == "x"
    assert never.stats()["policy"] == "learned-logistic"
