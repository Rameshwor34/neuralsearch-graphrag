"""The graph cache is plain gzipped JSON: round trip, and refusal of anything else."""

from __future__ import annotations

import gzip
import json
import pickle

import pytest

pytest.importorskip("networkx")

from neuralsearch.graph.build import (
    GraphCacheError,
    build_graph,
    graph_from_dict,
    graph_to_dict,
    load_graph,
    save_graph,
)
from neuralsearch.graph.entities import EntityExtractor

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


def edge_set(g):
    return {(tuple(sorted((a, b))), round(d["weight"], 9)) for a, b, d in g.graph.edges(data=True)}


def test_round_trip_keeps_graph_and_bookkeeping(graph_obj, tmp_path):
    path = tmp_path / "graphs" / "g.json.gz"
    save_graph(graph_obj, str(path))
    loaded = load_graph(str(path))

    assert set(loaded.graph.nodes) == set(graph_obj.graph.nodes)
    assert edge_set(loaded) == edge_set(graph_obj)
    assert all(loaded.graph.nodes[n]["kind"] in {"passage", "entity"} for n in loaded.graph)
    assert dict(loaded.texts) == dict(graph_obj.texts)
    assert loaded.entity_doc_freq == graph_obj.entity_doc_freq
    assert loaded.passage_entities == graph_obj.passage_entities
    assert loaded.min_df == graph_obj.min_df
    assert loaded.max_df_ratio == graph_obj.max_df_ratio
    assert loaded.dropped_entities == graph_obj.dropped_entities
    assert loaded.extractor is not None and loaded.extractor.backend == "regex"
    assert loaded.stats()["edges"] == graph_obj.stats()["edges"]


def test_loaded_graph_retrieves_like_the_original(graph_obj, tmp_path):
    from neuralsearch.graph.retriever import GraphRetriever

    class Base:
        def search(self, query, k=100):
            return [("d2", 1.0), ("d3", 0.5)][:k]

        def stats(self):
            return {}

    path = tmp_path / "g.json.gz"
    save_graph(graph_obj, str(path))
    original = GraphRetriever(graph_obj, Base(), hops=2, seed_k=2).search("heart disease", k=5)
    reloaded = GraphRetriever(load_graph(str(path)), Base(), hops=2, seed_k=2).search(
        "heart disease", k=5
    )
    assert [d for d, _ in reloaded] == [d for d, _ in original]


def test_file_is_plain_json(graph_obj, tmp_path):
    path = tmp_path / "g.json.gz"
    save_graph(graph_obj, str(path))
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    assert data["format"] == "neuralsearch-graph" and data["version"] == 2
    assert not list(tmp_path.glob("*.tmp*"))


class Boom:
    def __reduce__(self):
        return (pytest.fail, ("pickle payload was executed",))


def test_a_pickle_is_refused_without_running_it(tmp_path):
    path = tmp_path / "evil.json.gz"
    path.write_bytes(pickle.dumps(Boom()))
    with pytest.raises(GraphCacheError):
        load_graph(str(path))


def test_gzipped_pickle_is_refused(tmp_path):
    path = tmp_path / "evil.json.gz"
    with gzip.open(path, "wb") as handle:
        handle.write(pickle.dumps(Boom()))
    with pytest.raises(GraphCacheError):
        load_graph(str(path))


def test_truncated_file_is_refused(graph_obj, tmp_path):
    path = tmp_path / "g.json.gz"
    save_graph(graph_obj, str(path))
    path.write_bytes(path.read_bytes()[:40])
    with pytest.raises(GraphCacheError):
        load_graph(str(path))


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.update(format="other"), "not a neuralsearch graph"),
        (lambda d: d.update(version=1), "version"),
        (lambda d: d.update(version=99), "version"),
        (lambda d: d["edges"].append(["d1", "no-such-entity", 1.0]), "unknown node"),
        (lambda d: d["edges"].append(["d1", 5, 1.0]), "bad edge"),
        (lambda d: d["edges"].append(["d1", "aspirin", True]), "bad edge"),
        (lambda d: d.update(texts={"d1": 3}), "bad texts"),
        (lambda d: d["entity_doc_freq"].update(x=True), "bad entity_doc_freq"),
        (lambda d: d["extractor"].update(backend="nope"), "bad extractor"),
        (lambda d: d["params"].pop("min_df"), "bad params"),
        (lambda d: d["passage_entities"].pop("d1"), "passage_entities must match texts"),
        (lambda d: d["passage_entities"]["d1"].update(x=0), "bad passage_entities"),
        (lambda d: d["passage_entities"]["d1"].update(x="two"), "bad passage_entities"),
    ],
)
def test_malformed_data_is_refused(graph_obj, mutate, message):
    data = graph_to_dict(graph_obj)
    mutate(data)
    with pytest.raises(GraphCacheError, match=message):
        graph_from_dict(data)


def test_runner_rebuilds_over_a_bad_cache(tmp_path, monkeypatch):
    import neuralsearch.config as config
    from neuralsearch.bench.pipeline import BenchmarkRunner
    from neuralsearch.data.beir import BEIRDataset

    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    dataset = BEIRDataset(
        name="tiny",
        corpus={k: {"title": "", "text": v} for k, v in DOCS.items()},
        queries={},
        qrels={},
        split="none",
    )
    first = BenchmarkRunner(dataset).graph(base=None, extractor="regex")
    [cache] = (tmp_path / "graphs").glob("tiny-*.json.gz")
    cache.write_bytes(pickle.dumps(Boom()))

    rebuilt = BenchmarkRunner(dataset).graph(base=None, extractor="regex")
    assert rebuilt.graph_obj.n_passages == first.graph_obj.n_passages > 0
    assert load_graph(str(cache)).n_passages == first.graph_obj.n_passages
