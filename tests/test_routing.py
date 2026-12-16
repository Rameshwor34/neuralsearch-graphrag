"""Query router tests: feature extraction and hybrid/graph branch selection."""

from __future__ import annotations

import pytest

from neuralsearch.hybrid.router import RouterRetriever, query_features


class _StubBase:
    name = "stub-hybrid"

    def __init__(self, ranking):
        self.ranking = ranking
        self.calls: list[tuple[str, int]] = []

    def search(self, query, k=100):
        self.calls.append((query, k))
        return self.ranking[:k]

    def stats(self):
        return {"backend": "stub-hybrid"}


class _StubGraph:
    seed_k = 30

    def __init__(self, ranking):
        self.ranking = ranking
        self.seeds_seen: list[list[tuple[str, float]]] = []

    def expand(self, seeds, k=100, query=None):
        self.seeds_seen.append(list(seeds))
        return self.ranking[:k]

    def stats(self):
        return {"backend": "stub-graph"}


def _seeds(top1: float, top2: float):
    return [("d1", top1), ("d2", top2), ("d3", top2 / 2)]


def test_query_features_extracts_question_word_and_margin():
    features = query_features("Who painted the ceiling?", _seeds(0.03, 0.0294))
    assert features["question_word"] == "who"
    assert features["is_question"] is True
    assert features["tokens"] == 4
    assert features["relative_margin"] == pytest.approx(0.02, abs=1e-9)


def test_query_features_handles_short_and_empty_seeds():
    assert query_features("claim about cells", [])["relative_margin"] == 1.0
    assert query_features("claim about cells", [("d1", 0.03)])["relative_margin"] == 1.0
    features = query_features("ordinary statement", _seeds(0.03, 0.02))
    assert features["question_word"] == ""
    assert features["is_question"] is False


def test_query_features_counts_entities_when_extractor_given():
    class _Extractor:
        def extract(self, text):
            return ["a", "b", "c"]

    features = query_features("anything", _seeds(0.03, 0.03), extractor=_Extractor())
    assert features["entities"] == 3


def test_router_returns_hybrid_on_a_clear_margin():
    base = _StubBase([("d1", 0.03), ("d2", 0.02), ("d3", 0.01)])
    graph = _StubGraph([("g1", 1.0)])
    router = RouterRetriever(base, graph, margin_threshold=0.02)
    assert router.search("what is x", k=2) == [("d1", 0.03), ("d2", 0.02)]
    assert len(base.calls) == 1
    assert base.calls[0] == ("what is x", 30)
    assert graph.seeds_seen == []
    assert router.decision("what is x", base.ranking)["route"] == "hybrid"


def test_router_expands_graph_on_a_near_tie():
    base = _StubBase(_seeds(0.03, 0.0294))
    graph = _StubGraph([("g1", 1.0), ("g2", 0.5)])
    router = RouterRetriever(base, graph, margin_threshold=0.02)
    assert router.search("what is x", k=2) == [("g1", 1.0), ("g2", 0.5)]
    assert len(base.calls) == 1, "base must not be searched twice"
    assert graph.seeds_seen == [base.ranking]
    assert router.decision("what is x", base.ranking)["route"] == "graph"


def test_router_handles_empty_seeds_and_negative_threshold():
    router = RouterRetriever(_StubBase([]), _StubGraph([("g1", 1.0)]))
    assert router.search("nothing", k=5) == []
    with pytest.raises(ValueError):
        RouterRetriever(_StubBase([]), _StubGraph([]), margin_threshold=-0.1)


def test_router_stats_reports_policy():
    router = RouterRetriever(_StubBase(_seeds(0.03, 0.02)), _StubGraph([]), label="routed")
    stats = router.stats()
    assert router.name == "routed"
    assert stats["backend"] == "query-router"
    assert stats["policy"] == "relative-margin"
    assert stats["margin_threshold"] == 0.02


def test_router_matches_graph_expansion_when_routed():
    from neuralsearch.graph.build import build_graph
    from neuralsearch.graph.entities import EntityExtractor
    from neuralsearch.graph.retriever import GraphRetriever

    docs = {
        "d1": "Aspirin reduces the risk of heart attack.",
        "d2": "Statins lower cholesterol levels in heart disease.",
        "d3": "Metformin treats type 2 diabetes and insulin sensitivity.",
    }
    graph_obj = build_graph(docs, extractor=EntityExtractor(backend="regex"), progress=False)
    graph = GraphRetriever(graph_obj, _StubBase([]), hops=2, seed_k=2)
    seeds = [("d1", 0.03), ("d2", 0.0299)]
    expected = graph.expand(seeds, k=3)

    base = _StubBase(seeds)
    router = RouterRetriever(base, graph, margin_threshold=0.02)
    assert router.search("aspirin heart", k=3) == expected
    assert len(base.calls) == 1
