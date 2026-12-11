"""BM25 tests: hand-computed values, ranking behaviour, parity with rank_bm25."""

from __future__ import annotations

import math

import numpy as np
import pytest

from neuralsearch.lexical.bm25 import BM25Config, BM25Index, tokenize


def test_tokenize_handles_punctuation_and_case():
    assert tokenize("Heart-Attack, ASPIRIN! aspirin_50mg") == [
        "heart",
        "attack",
        "aspirin",
        "aspirin",
        "50mg",
    ]


def test_hand_computed_single_term_scores():
    docs = ["alpha", "alpha alpha", "beta"]
    index = BM25Index(BM25Config(k1=1.2, b=0.75)).build(["d1", "d2", "d3"], docs)

    n, df, avgdl = 3, 2, 4 / 3
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    scores = index.scores("alpha")

    expected_d1 = idf * (1 * (1.2 + 1)) / (1 + 1.2 * (1 - 0.75 + 0.75 * 1 / avgdl))
    expected_d2 = idf * (2 * (1.2 + 1)) / (2 + 1.2 * (1 - 0.75 + 0.75 * 2 / avgdl))
    assert scores[0] == pytest.approx(expected_d1, rel=1e-9)
    assert scores[1] == pytest.approx(expected_d2, rel=1e-9)
    assert scores[2] == 0.0


def test_unseen_terms_score_zero():
    index = BM25Index().build(["d1", "d2"], ["red apple", "green pear"])
    assert index.scores("zebra").sum() == 0.0
    assert index.search("zebra") == []


def test_search_orders_by_score_and_respects_top_k(tiny_texts):
    ids, texts = tiny_texts
    index = BM25Index().build(ids, texts)
    hits = index.search("aspirin heart attack", top_k=3)
    assert hits[0][0] == "d1"
    # only d1 and d4 contain any of these terms
    assert len(hits) == 2
    scores = [score for _, score in hits]
    assert scores == sorted(scores, reverse=True)

    broad = index.search("heart disease", top_k=5)
    assert len(broad) >= 2
    assert [score for _, score in broad] == sorted((s for _, s in broad), reverse=True)


def test_tie_break_is_stable():
    index = BM25Index().build(["d1", "d2", "d3"], ["same text", "same text", "same text"])
    hits = index.search("text", top_k=3)
    assert [doc for doc, _ in hits] == ["d1", "d2", "d3"]


def test_length_normalisation_decreases_with_b():
    docs = ["apple", "apple " * 40]
    plain = BM25Index(BM25Config(b=0.0)).build(["short", "long"], docs).scores("apple")
    normed = BM25Index(BM25Config(b=1.0)).build(["short", "long"], docs).scores("apple")
    # with b=1 the long document is penalised harder relative to the short one
    assert normed[1] / normed[0] < plain[1] / plain[0]


def test_idf_modes_differ():
    docs = ["apple", "apple", "apple", "banana"]
    lucene = BM25Index(BM25Config(idf_mode="lucene")).build(list("abcd"), docs)
    robertson = BM25Index(BM25Config(idf_mode="robertson")).build(list("abcd"), docs)
    assert lucene.idf["apple"] > 0
    # df = 3 of 4 documents: Robertson is negative, floored at epsilon*avg_idf,
    # and here avg_idf is exactly 0, so the floor is 0.
    assert robertson.idf["apple"] >= 0
    assert robertson.idf["apple"] < lucene.idf["apple"]
    # for a rare term the two forms differ by the +1 inside the log
    assert lucene.idf["banana"] == pytest.approx(math.log(1 + math.exp(robertson.idf["banana"])))


def test_empty_corpus():
    index = BM25Index().build([], [])
    assert index.search("anything") == []
    assert index.stats()["documents"] == 0


def test_invalid_config():
    with pytest.raises(ValueError):
        BM25Config(k1=-1)
    with pytest.raises(ValueError):
        BM25Config(b=1.5)
    with pytest.raises(ValueError):
        BM25Index().build(["a", "b"], ["only one"])


def test_index_size_is_positive(tiny_texts):
    ids, texts = tiny_texts
    index = BM25Index().build(ids, texts)
    assert index.index_size_bytes > 0
    assert index.stats()["postings"] > 0


def test_batch_search_matches_single(tiny_texts):
    ids, texts = tiny_texts
    index = BM25Index().build(ids, texts)
    batch = index.search_batch(["aspirin", "cholesterol"], top_k=2)
    assert batch[0] == index.search("aspirin", top_k=2)
    assert batch[1] == index.search("cholesterol", top_k=2)


def test_parity_with_rank_bm25():
    """Same formula, same tokenizer -> same scores as the reference library."""
    rank_bm25 = pytest.importorskip("rank_bm25")

    corpus = [
        "aspirin reduces the risk of heart attack in patients with coronary disease",
        "statins lower cholesterol and reduce cardiovascular events in adults",
        "regular exercise improves cardiovascular health and lowers blood pressure",
        "coffee consumption has no clear effect on heart disease risk",
        "short sleep duration is associated with higher blood pressure readings",
    ]
    tokenized = [tokenize(text) for text in corpus]
    reference = rank_bm25.BM25Okapi(tokenized, k1=1.5, b=0.75, epsilon=0.25)
    index = BM25Index(BM25Config(k1=1.5, b=0.75, idf_mode="robertson", epsilon=0.25))
    index.build([f"d{i}" for i in range(len(corpus))], corpus)

    for query in ["aspirin heart attack", "blood pressure", "cholesterol exercise"]:
        expected = reference.get_scores(tokenize(query))
        actual = index.scores(query)
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
