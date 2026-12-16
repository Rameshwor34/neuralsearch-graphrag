"""GraphRAG tests: extraction, bipartite build, communities, retrieval paths."""

from __future__ import annotations

import pytest

from neuralsearch.graph.build import build_graph
from neuralsearch.graph.entities import EntityExtractor, normalise_entity

DOCS = {
    "d1": "Aspirin reduces the risk of heart attack. Cardiologists prescribe aspirin widely.",
    "d2": "Statins lower cholesterol levels in patients with heart disease.",
    "d3": "Metformin treats type 2 diabetes and improves insulin sensitivity.",
    "d4": "Insulin resistance links diabetes to heart disease in many patients.",
    "d5": "Regular exercise lowers blood pressure and improves insulin sensitivity.",
}


@pytest.fixture(scope="module")
def graph_obj():
    return build_graph(DOCS, extractor=EntityExtractor(backend="regex"), progress=False)


def test_normalise_entity():
    assert normalise_entity("  Heart-ATTACK risk ") == "heart attack risk"
    assert normalise_entity("the of and") == ""


def test_regex_extractor_finds_capitalised_phrases():
    extractor = EntityExtractor(backend="regex")
    entities = extractor.extract("Aspirin reduces Heart Attack risk in Adults")
    assert "aspirin" in entities
    assert len(entities) <= 32


def test_unknown_extractor_backend_is_rejected():
    with pytest.raises(ValueError):
        EntityExtractor(backend="nope")


def test_blank_extractor_forces_blank_pipeline():
    pytest.importorskip("spacy")
    assert EntityExtractor(backend="blank").loaded_backend == "spacy-blank"
    assert EntityExtractor(backend="regex").loaded_backend == "regex"


def test_numeric_noise_is_not_an_entity():
    extractor = EntityExtractor(backend="regex")
    entities = extractor.extract("In 1996 has 2000 six studies of HbA1c levels and risk.")
    assert "1996 has" not in entities
    assert "2000 six" not in entities
    assert all(any(c.isalpha() for c in entity) for entity in entities)


def test_graph_is_bipartite(graph_obj):
    graph = graph_obj.graph
    for u, v in graph.edges:
        assert u.startswith(("p:", "e:"))
        assert u[0] != v[0], "edges must connect a passage to an entity"


def test_graph_counts(graph_obj):
    assert graph_obj.n_passages <= len(DOCS)
    assert graph_obj.n_entities > 0
    assert graph_obj.n_passages > 0


def test_entity_lookup_round_trip(graph_obj):
    entities = graph_obj.entities_for("d1")
    assert entities
    assert "d1" in graph_obj.passages_for(entities[0])


def test_missing_doc_returns_empty(graph_obj):
    assert graph_obj.entities_for("missing") == []
    assert graph_obj.passages_for("missing entity") == []


def test_shared_entity_bridges_passages(graph_obj):
    """d2 and d4 should share at least one entity (heart disease)."""
    shared = set(graph_obj.entities_for("d2")) & set(graph_obj.entities_for("d4"))
    assert shared


def test_max_df_ratio_drops_common_entities():
    docs = {f"d{i}": "common entity here" for i in range(10)}
    graph_obj = build_graph(
        docs, extractor=EntityExtractor(backend="regex"), max_df_ratio=0.1, progress=False
    )
    assert graph_obj.n_entities == 0 or graph_obj.dropped_entities > 0


def test_communities_are_partitions(graph_obj):
    from neuralsearch.graph.communities import detect_communities

    communities = detect_communities(graph_obj, seed=1)
    seen: set[str] = set()
    for group in communities:
        assert len(group) == len(set(group))
        assert not (seen & set(group))
        seen |= set(group)


def test_community_summaries(graph_obj):
    from neuralsearch.graph.communities import community_summaries, detect_communities

    communities = detect_communities(graph_obj, seed=1)
    summaries = community_summaries(graph_obj, communities, max_communities=3, use_ollama=False)
    for summary in summaries:
        assert summary["method"] == "extractive"
        assert summary["summary"] != "" or summary["passages"] == []


class _StubRetriever:
    name = "stub"

    def __init__(self, ranking):
        self.ranking = ranking
        self.calls = 0

    def search(self, query, k=100):
        self.calls += 1
        return self.ranking[:k]

    def stats(self):
        return {"backend": "stub"}


def test_graph_retriever_fuses_seed_and_expansion(graph_obj):
    from neuralsearch.graph.retriever import GraphRetriever

    base = _StubRetriever([("d2", 1.0), ("d3", 0.5)])
    retriever = GraphRetriever(
        graph_obj, base, hops=2, seed_k=2, extractor=EntityExtractor(backend="regex")
    )
    hits = retriever.search("heart disease drugs", k=5)
    assert hits
    assert base.calls == 1
    assert any(doc in {"d2", "d3", "d4"} for doc, _ in hits)


def test_graph_retriever_explain(graph_obj):
    from neuralsearch.graph.retriever import GraphRetriever

    base = _StubRetriever([("d2", 1.0), ("d4", 0.8)])
    retriever = GraphRetriever(
        graph_obj, base, hops=2, seed_k=2, extractor=EntityExtractor(backend="regex")
    )
    explanation = retriever.explain("heart disease drugs", "d4", k=5)
    assert explanation["seed_rank"] in (1, 2, None)
    assert "doc_entities" in explanation


def test_graph_retriever_handles_empty_seeds(graph_obj):
    from neuralsearch.graph.retriever import GraphRetriever

    retriever = GraphRetriever(
        graph_obj, _StubRetriever([]), extractor=EntityExtractor(backend="regex")
    )
    assert retriever.search("nothing", k=5) == []


def test_bridging_path():
    graph_obj = build_graph(DOCS, extractor=EntityExtractor(backend="regex"), progress=False)
    from neuralsearch.graph.retriever import GraphRetriever

    retriever = GraphRetriever(
        graph_obj, _StubRetriever([]), extractor=EntityExtractor(backend="regex")
    )
    path = retriever.bridging_path("d2", "d4")
    assert path is None or path[0].startswith("passage:")


def test_query_entities_seed_the_walk(graph_obj):
    from neuralsearch.graph.retriever import GraphRetriever

    extractor = EntityExtractor(backend="regex")
    nodes = GraphRetriever(graph_obj, _StubRetriever([]), extractor=extractor).query_entity_nodes(
        "What does Metformin treat?"
    )
    plain = GraphRetriever(graph_obj, _StubRetriever([("d1", 1.0)]), seed_k=1, extractor=extractor)
    seeded = GraphRetriever(
        graph_obj,
        _StubRetriever([("d1", 1.0)]),
        seed_k=1,
        extractor=extractor,
        query_entity_weight=0.5,
    )
    query = "What does Metformin treat?"
    if nodes:  # the regex backend finds "metformin" in the graph
        assert all(0 < w <= 1 for w in nodes.values())
        before = [doc for doc, _ in plain.search(query, k=5)]
        after = [doc for doc, _ in seeded.search(query, k=5)]
        assert "d3" in after and (
            after.index("d3") <= before.index("d3") if "d3" in before else True
        )
    with pytest.raises(ValueError):
        GraphRetriever(graph_obj, _StubRetriever([]), query_entity_weight=1.0)


def test_title_links_connect_a_mention_to_the_named_passage():
    docs = {
        "a": "Pierre Curie shared the prize with Marie Curie in 1903.",
        "b": "She was born in Warsaw and studied in Paris.",
        "c": "Rome is the capital of Italy.",
        "d": "Lisbon is the capital of Portugal.",
        "e": "Oslo is the capital of Norway.",
        "f": "Bern is the capital of Switzerland.",
        "g": "Vienna is the capital of Austria.",
        "h": "Madrid is the capital of Spain.",
    }
    titles = {"a": "Pierre Curie", "b": "Marie Curie"}
    extractor = EntityExtractor(backend="regex")
    plain = build_graph(docs, extractor=extractor, progress=False)
    linked = build_graph(docs, extractor=extractor, progress=False, titles=titles)
    assert "b" not in plain.passages_for("marie curie")
    assert set(linked.passages_for("marie curie")) == {"a", "b"}
    assert "marie curie" in linked.entities_for("b")
