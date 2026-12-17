"""Tuned and query-adaptive fusion weights on synthetic rankings."""

from __future__ import annotations

import random

import numpy as np
import pytest

from neuralsearch.eval import fusion_study as fs


def _rankings(seed: int = 0, n: int = 200):
    """Half the queries are found by BM25 only, half by dense only.

    The lexical side is confident (a large top margin) exactly when it is right,
    so a per-query weight can be learned; one global weight cannot do both.
    """
    rng = random.Random(seed)
    queries, lexical, dense, qrels = {}, {}, {}, {}
    for i in range(n):
        qid = f"q{i}"
        queries[qid] = "word " * rng.randint(2, 9)
        gold = f"g{i}"
        # Both sides share their noise, so an even weight lets it outvote the gold.
        noise = [f"n{i}_{j}" for j in range(10)]
        lex_right = i % 2 == 0
        lex = ([gold] if lex_right else []) + noise
        den = ([] if lex_right else [gold]) + noise
        lex_scores = [10.0, 3.0] if lex_right else [3.0, 2.9]
        lexical[qid] = [
            (d, lex_scores[0] if j == 0 else lex_scores[1] - 0.1 * j) for j, d in enumerate(lex)
        ]
        dense[qid] = [(d, 0.9 - 0.01 * j) for j, d in enumerate(den)]
        qrels[qid] = {gold: 1}
    return queries, lexical, dense, qrels


def test_fuse_endpoints_and_errors():
    lex = [("a", 2.0), ("b", 1.0)]
    den = [("b", 0.9), ("c", 0.8)]
    assert fs.fuse(lex, den, 0.0, "rrf")[0][0] == "a"
    assert fs.fuse(lex, den, 1.0, "rrf")[0][0] == "b"
    assert fs.fuse(lex, den, 0.0, "cc")[0][0] == "a"
    with pytest.raises(ValueError):
        fs.fuse(lex, den, 0.5, "max")
    with pytest.raises(ValueError):
        fs.score(lex, {"a": 1}, "MAP@10")


def test_features():
    f = fs.fusion_features("two words", [("a", 2.0), ("b", 1.0)], [("a", 1.0)])
    assert f["lex_margin"] == 0.5 and f["dense_margin"] == 0.0
    assert f["top1_agree"] == 1.0 and f["overlap_10"] == 0.5 and f["tokens"] == 2.0
    assert set(fs.FUSION_FEATURES) == set(f)


def test_adaptive_beats_any_single_weight():
    table = fs.build_table(*_rankings(), method="rrf")
    assert table.values.shape == (200, len(fs.ALPHAS))
    result = fs.cross_validate(table)
    m = result["means"]
    assert m["oracle"] == pytest.approx(1.0)
    assert m["adaptive"] > m["tuned"] + 0.1
    assert m["adaptive"] > m["equal"] + 0.1
    assert set(result["per_query"]) == {
        "equal",
        "lexical-only",
        "dense-only",
        "tuned",
        "adaptive",
        "oracle",
    }
    assert "per_query" not in fs.summary(result)
    assert len(result["alpha_curve"]) == len(fs.ALPHAS)


def test_ridge_round_trip():
    features = [{name: float(i) for name in fs.FUSION_FEATURES} for i in range(10)]
    values = np.tile(np.linspace(0, 1, len(fs.ALPHAS)), (10, 1))
    model = fs.fit_ridge(features, values)
    assert (fs.predict_alpha_index(model, features) == len(fs.ALPHAS) - 1).all()
