"""Changing a BM25 index in place gives the same scores as rebuilding it."""

from __future__ import annotations

import random
import time

import numpy as np
import pytest

from neuralsearch.lexical import bm25 as bm25_module
from neuralsearch.lexical.bm25 import BM25Config, BM25Index
from neuralsearch.lexical.retriever import BM25Retriever

WORDS = (
    "aspirin heart attack stroke risk dose trial patients blood pressure cancer cell "
    "gene protein vaccine virus immune response kettle warranty return refund shipping "
    "नेपाल काठमाडौं 北京 大学"
).split()

QUERIES = [
    "aspirin heart attack",
    "blood pressure trial",
    "cancer gene protein",
    "vaccine immune response",
    "kettle warranty refund",
    "नेपाल काठमाडौं",
    "北京大学",
    "zebra",
]


def random_text(rng: random.Random) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 30)))


def live_scores(index: BM25Index, query: str) -> dict[str, float]:
    """Score per live document id, so indexes with different slots compare."""
    scores = index.scores(query)
    return {
        doc_id: float(scores[slot])
        for slot, doc_id in enumerate(index.doc_ids)
        if index.alive[slot]
    }


def assert_same(index: BM25Index, docs: dict[str, str]) -> None:
    """``index`` scores and ranks like a fresh build over ``docs`` (in order)."""
    fresh = BM25Index(index.config).build(list(docs), list(docs.values()))
    assert index.n_docs == fresh.n_docs == len(docs)
    assert index.avgdl == pytest.approx(fresh.avgdl, rel=1e-12)
    assert set(index.postings) == set(fresh.postings)
    for term in fresh.postings:
        assert index.idf[term] == pytest.approx(fresh.idf[term], rel=1e-12)
    for query in QUERIES:
        got, want = live_scores(index, query), live_scores(fresh, query)
        assert got.keys() == want.keys()
        for doc_id, score in want.items():
            assert got[doc_id] == pytest.approx(score, rel=1e-12, abs=1e-12)
        hits, expected = index.search(query, top_k=10), fresh.search(query, top_k=10)
        assert [round(s, 9) for _, s in hits] == [round(s, 9) for _, s in expected]


@pytest.mark.parametrize("idf_mode", ["lucene", "robertson"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_changes_match_a_rebuild(seed, idf_mode):
    rng = random.Random(seed)
    config = BM25Config(idf_mode=idf_mode)
    docs = {f"d{i}": random_text(rng) for i in range(60)}
    index = BM25Index(config).build(list(docs), list(docs.values()))
    next_id = 60
    for _ in range(40):
        action = rng.random()
        if action < 0.4 and docs:
            gone = rng.sample(sorted(docs), k=min(len(docs), rng.randint(1, 5)))
            index.remove(gone, [docs[d] for d in gone])
            for d in gone:
                del docs[d]
        elif action < 0.7 and docs:
            # Replace: remove, then add the same id with a new text at the end.
            doc_id = rng.choice(sorted(docs))
            index.remove([doc_id], [docs.pop(doc_id)])
            docs[doc_id] = random_text(rng)
            index.add([doc_id], [docs[doc_id]])
        else:
            new = {f"d{next_id + i}": random_text(rng) for i in range(rng.randint(1, 4))}
            next_id += len(new)
            index.add(list(new), list(new.values()))
            docs.update(new)
        assert_same(index, docs)


def test_compaction_keeps_order_and_scores(monkeypatch):
    monkeypatch.setattr(bm25_module, "COMPACT_MIN_DEAD", 3)
    rng = random.Random(7)
    docs = {f"d{i}": random_text(rng) for i in range(12)}
    index = BM25Index().build(list(docs), list(docs.values()))

    index.remove(["d1", "d2"], [docs.pop("d1"), docs.pop("d2")])
    assert index.dead == 2
    assert len(index.doc_ids) == 12

    index.remove(["d5"], [docs.pop("d5")])
    # 3 of 12 slots are empty: at the 25 % share with the lowered minimum.
    assert index.dead == 0
    assert index.doc_ids == list(docs)
    assert index.alive.all()
    for term, (ids, _) in index.postings.items():
        assert np.all(np.diff(ids) > 0), term
        assert ids.max() < len(index.doc_ids)
    assert_same(index, docs)

    index.add(["d99"], ["kettle warranty"])
    docs["d99"] = "kettle warranty"
    assert_same(index, docs)
    assert index.search("kettle warranty", top_k=1)[0][0] in {
        d for d, t in docs.items() if "kettle" in t or "warranty" in t
    }


def test_removed_documents_never_come_back():
    index = BM25Index().build(["a", "b", "c"], ["red apple", "green apple", "red pear"])
    index.remove(["a"], ["red apple"])
    assert "a" not in index
    assert {d for d, _ in index.search("red apple", top_k=10)} == {"b", "c"}
    assert all(d != "a" for d, _ in index.search("red", top_k=10))
    assert index.stats()["documents"] == 2
    assert index.stats()["removed_slots"] == 1


def test_removing_every_document_leaves_an_empty_index():
    index = BM25Index().build(["a", "b"], ["one two", "two three"])
    index.remove(["a", "b"], ["one two", "two three"])
    assert index.n_docs == 0
    assert index.postings == {}
    assert index.search("two") == []
    assert index.avgdl == 0.0
    index.add(["c"], ["two"])
    assert [d for d, _ in index.search("two")] == ["c"]


def test_add_rejects_known_and_repeated_ids():
    index = BM25Index().build(["a"], ["one"])
    with pytest.raises(ValueError, match="already indexed"):
        index.add(["a"], ["again"])
    with pytest.raises(ValueError, match="unique"):
        index.add(["b", "b"], ["x", "y"])
    with pytest.raises(ValueError, match="same length"):
        index.add(["b"], [])
    assert index.add([], []) == 0
    assert index.n_docs == 1


def test_remove_with_a_wrong_text_changes_nothing():
    index = BM25Index().build(["a", "b"], ["red apple", "green pear"])
    before = live_scores(index, "red apple pear")
    with pytest.raises(ValueError, match="does not match"):
        index.remove(["a"], ["blue apple"])
    with pytest.raises(ValueError, match="does not match"):
        index.remove(["a"], ["red apple apple"])
    assert "a" in index
    assert live_scores(index, "red apple pear") == before
    assert index.remove(["missing"], ["anything"]) == 0


def test_retriever_update_applies_in_place_and_falls_back_to_a_rebuild():
    texts = {"a": "red apple", "b": "green pear", "c": "red pear"}
    retriever = BM25Retriever(list(texts), list(texts.values()))
    index = retriever.index

    def everything():
        return list(texts), list(texts.values())

    removed = {"a": texts.pop("a")}
    texts["d"] = "yellow apple"
    how = retriever.update(removed, {"d": "yellow apple"}, everything)
    assert how == "incremental"
    assert retriever.index is index
    assert_same(retriever.index, texts)
    assert retriever.stats()["last_update_s"] >= 0

    # A removed text that no longer matches makes the retriever rebuild.
    how = retriever.update({"b": "not what was indexed"}, {}, everything)
    assert how == "rebuild"
    assert retriever.index is not index
    assert_same(retriever.index, texts)


def test_an_update_is_much_cheaper_than_a_rebuild():
    rng = random.Random(3)
    docs = {f"d{i}": random_text(rng) for i in range(20_000)}
    index = BM25Index().build(list(docs), list(docs.values()))

    start = time.perf_counter()
    BM25Index().build(list(docs), list(docs.values()))
    rebuild = time.perf_counter() - start

    start = time.perf_counter()
    for i in range(20):
        index.remove([f"d{i}"], [docs.pop(f"d{i}")])
        docs[f"n{i}"] = random_text(rng)
        index.add([f"n{i}"], [docs[f"n{i}"]])
    per_change = (time.perf_counter() - start) / 20

    # One change touches a few dozen postings; a rebuild re-reads 20,000
    # documents. The margin is wide so a slow CI machine cannot flip it.
    assert per_change * 5 < rebuild
    assert_same(index, docs)
