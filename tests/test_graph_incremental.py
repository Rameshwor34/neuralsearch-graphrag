"""Incremental graph changes: edge weights and rankings must match a cold build."""

from __future__ import annotations

import random

import pytest

pytest.importorskip("networkx")

from neuralsearch.graph.build import (
    add_passages,
    build_graph,
    load_graph,
    remove_passages,
    save_graph,
    update_passages,
)
from neuralsearch.graph.entities import EntityExtractor
from neuralsearch.graph.retriever import GraphRetriever


class _Seeds:
    """Return a fixed seed list filtered to the passages that still exist."""

    name = "seeds"

    def __init__(self, doc_ids: list[str]) -> None:
        self.doc_ids = doc_ids

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        hits = [(doc_id, 1.0 / (rank + 1)) for rank, doc_id in enumerate(self.doc_ids)]
        return hits[:k]

    def stats(self) -> dict[str, str]:
        return {"backend": "seeds"}


def _signature(graph_obj) -> tuple[set[str], dict[tuple[str, str], float]]:
    edges = {
        tuple(sorted((str(u), str(v)))): float(data["weight"])
        for u, v, data in graph_obj.graph.edges(data=True)
    }
    return set(graph_obj.graph.nodes), edges


def _run(graph_obj, doc_ids: list[str], query: str = "alpha") -> list[tuple[str, float]]:
    seeds = _Seeds([doc_id for doc_id in doc_ids if doc_id in graph_obj.texts])
    retriever = GraphRetriever(
        graph_obj,
        seeds,
        hops=2,
        seed_k=5,
        extractor=EntityExtractor(backend="regex"),
    )
    return retriever.search(query, k=10)


def _fresh(docs: dict[str, str], **kwargs):
    return build_graph(
        docs,
        extractor=EntityExtractor(backend="regex"),
        progress=False,
        **kwargs,
    )


def _assert_matches(graph_obj, docs: dict[str, str], **kwargs) -> None:
    fresh = _fresh(docs, **kwargs)
    nodes, edges = _signature(graph_obj)
    fresh_nodes, fresh_edges = _signature(fresh)
    assert nodes == fresh_nodes
    assert edges == pytest.approx(fresh_edges)
    assert graph_obj.entity_doc_freq == fresh.entity_doc_freq
    assert graph_obj.dropped_entities == fresh.dropped_entities
    assert dict(graph_obj.texts) == dict(fresh.texts)
    assert graph_obj.passage_entities == fresh.passage_entities
    assert _run(graph_obj, list(docs)) == _run(fresh, list(docs))


BASE = {
    f"p{i}": (
        ("Alpha " if i in {0, 1, 2} else "")
        + ("Beta " if i in {1, 4} else "")
        + f"topic{i} passage {i} discusses clinical evidence"
    )
    for i in range(8)
}


def test_incremental_add_recomputes_existing_edge_weights():
    graph_obj = _fresh(BASE, max_df_ratio=0.5)
    before = _signature(graph_obj)[1]
    added = add_passages(
        graph_obj,
        {"p8": "Alpha gamma topic8 passage 8 discusses clinical evidence"},
    )
    docs = {**BASE, "p8": "Alpha gamma topic8 passage 8 discusses clinical evidence"}
    assert added > 0
    _assert_matches(graph_obj, docs, max_df_ratio=0.5)
    after = _signature(graph_obj)[1]
    old_alpha = {key: value for key, value in before.items() if "e:alpha" in key}
    new_alpha = {key: value for key, value in after.items() if "e:alpha" in key}
    assert old_alpha and old_alpha != new_alpha, "existing Alpha edges kept their old weights"


def test_incremental_remove_restores_weights_and_drops_entities():
    docs = {
        **BASE,
        "p8": "Alpha gamma topic8 passage 8 discusses clinical evidence",
    }
    graph_obj = _fresh(docs, max_df_ratio=0.5)
    removed = remove_passages(graph_obj, ["p8"])
    assert removed >= 1
    _assert_matches(graph_obj, BASE, max_df_ratio=0.5)


def test_dropped_entity_revives_when_the_document_cap_grows():
    docs = dict(BASE)
    # Alpha appears in 3 of 8 passages, over cap=int(0.25 * 8) = 2.
    graph_obj = _fresh(docs, max_df_ratio=0.25)
    assert "e:alpha" not in graph_obj.graph
    extra = {f"q{i}": f"topic q{i} passage discusses other clinical evidence" for i in range(4)}
    add_passages(graph_obj, extra)
    docs.update(extra)
    # 12 passages give cap=3, so Alpha is kept again, including on old passages.
    assert "e:alpha" in graph_obj.graph
    _assert_matches(graph_obj, docs, max_df_ratio=0.25)


def test_kept_entity_drops_when_removal_shrinks_the_cap():
    extra = {f"q{i}": f"topic q{i} passage discusses other clinical evidence" for i in range(4)}
    docs = {**BASE, **extra}
    graph_obj = _fresh(docs, max_df_ratio=0.25)
    assert "e:alpha" in graph_obj.graph
    remove_passages(graph_obj, list(extra))
    assert "e:alpha" not in graph_obj.graph
    _assert_matches(graph_obj, BASE, max_df_ratio=0.25)


def test_isolated_passage_is_cached_and_removed_cleanly():
    docs = dict(BASE)
    graph_obj = _fresh(docs, max_df_ratio=0.5)
    isolated = {"iso": "the and of in on"}
    add_passages(graph_obj, isolated)
    docs.update(isolated)
    assert "p:iso" not in graph_obj.graph
    assert "iso" in graph_obj.texts and "iso" in graph_obj.passage_entities
    _assert_matches(graph_obj, docs, max_df_ratio=0.5)
    assert remove_passages(graph_obj, ["iso"]) == 0
    assert "iso" not in graph_obj.texts
    _assert_matches(graph_obj, BASE, max_df_ratio=0.5)


def test_random_changes_match_a_cold_build_after_every_step():
    rng = random.Random(7)
    words = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"]
    pool = {
        f"r{i}": " ".join(
            [
                *(rng.sample(words, 2)),
                f"topic{i}",
                "passage",
                "clinical",
                "evidence",
                f"unit{i}",
            ]
        )
        for i in range(24)
    }
    ids = list(pool)
    docs = {doc_id: pool[doc_id] for doc_id in ids[:10]}
    graph_obj = _fresh(docs, max_df_ratio=0.5)
    for step in range(40):
        existing = list(docs)
        unseen = [doc_id for doc_id in ids if doc_id not in docs]
        choice = rng.random()
        if choice < 0.35 and unseen:
            doc_id = rng.choice(unseen)
            add_passages(graph_obj, {doc_id: pool[doc_id]})
            docs[doc_id] = pool[doc_id]
        elif choice < 0.65 and existing:
            doc_ids = rng.sample(existing, k=min(len(existing), rng.randint(1, 2)))
            remove_passages(graph_obj, doc_ids)
            for doc_id in doc_ids:
                docs.pop(doc_id, None)
        elif existing:
            doc_id = rng.choice(existing)
            text = " ".join(rng.sample(words, 3)) + f" updated topic{step} clinical evidence"
            add_passages(graph_obj, {doc_id: text})
            docs[doc_id] = text
        _assert_matches(graph_obj, docs, max_df_ratio=0.5)


def test_incremental_changes_survive_a_saved_graph_round_trip(tmp_path):
    graph_obj = _fresh(BASE, max_df_ratio=0.5)
    path = tmp_path / "graph.json.gz"
    save_graph(graph_obj, str(path))
    loaded = load_graph(str(path))
    new_text = "Alpha delta topic8 passage 8 discusses clinical evidence"
    add_passages(loaded, {"p8": new_text, "p9": "Gamma Beta topic9 clinical evidence"})
    docs = {**BASE, "p8": new_text, "p9": "Gamma Beta topic9 clinical evidence"}
    remove_passages(loaded, ["p2"])
    docs.pop("p2")
    _assert_matches(loaded, docs, max_df_ratio=0.5)


def test_update_passages_combines_remove_and_add_in_one_step():
    graph_obj = _fresh(BASE, max_df_ratio=0.5)
    docs = dict(BASE)
    removed_nodes, net_edges = update_passages(
        graph_obj,
        remove=["p0", "p1"],
        add={"p1#0": "Alpha Beta topic1", "p1#1": "Gamma clinical evidence"},
    )
    assert removed_nodes == 2
    assert isinstance(net_edges, int)
    docs.pop("p0")
    docs.pop("p1")
    docs["p1#0"] = "Alpha Beta topic1"
    docs["p1#1"] = "Gamma clinical evidence"
    _assert_matches(graph_obj, docs, max_df_ratio=0.5)
    assert update_passages(graph_obj) == (0, 0)
