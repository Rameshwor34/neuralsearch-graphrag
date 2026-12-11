"""Reciprocal rank fusion tests."""

from __future__ import annotations

import pytest

from neuralsearch.hybrid.rrf import reciprocal_rank_fusion, rrf_from_run, weighted_fusion


def test_rrf_prefers_documents_in_both_lists():
    a = [("d1", 10.0), ("d2", 9.0), ("d3", 8.0)]
    b = [("d2", 0.9), ("d4", 0.8), ("d1", 0.7)]
    fused = dict(reciprocal_rank_fusion([a, b], k=60))
    assert fused["d2"] > fused["d3"]
    assert fused["d2"] > fused["d4"]
    assert fused["d1"] > fused["d3"]


def test_rrf_scores_follow_the_formula():
    a = [("d1", 5.0), ("d2", 4.0)]
    fused = dict(reciprocal_rank_fusion([a], k=0))
    assert fused["d1"] == pytest.approx(1.0)
    assert fused["d2"] == pytest.approx(0.5)


def test_rrf_weights_shift_the_ranking():
    a = [("x", 1.0), ("y", 0.0)]
    b = [("y", 1.0), ("x", 0.0)]
    ab = reciprocal_rank_fusion([a, b], k=60, weights=[1.0, 0.0])
    assert ab[0][0] == "x"
    ba = reciprocal_rank_fusion([a, b], k=60, weights=[0.0, 1.0])
    assert ba[0][0] == "y"


def test_rrf_top_k_truncation():
    a = [(f"d{i}", float(i)) for i in range(10)]
    assert len(reciprocal_rank_fusion([a], top_k=3)) == 3


def test_rrf_validates_inputs():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[("a", 1.0)]], k=60, weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[("a", 1.0)]], k=-5)


def test_rrf_from_run_uses_ranks():
    run = {"bm25": {"d1": 2.0, "d2": 1.0}, "dense": {"d2": 0.9, "d1": 0.1}}
    fused = dict(rrf_from_run(run))
    assert fused["d1"] == fused["d2"]


def test_weighted_fusion_normalisation():
    a = [("d1", 100.0), ("d2", 0.0)]
    b = [("d2", 1.0), ("d1", 0.0)]
    fused = dict(weighted_fusion([a, b], normalise=True))
    assert fused["d1"] == pytest.approx(fused["d2"])
    raw = dict(weighted_fusion([a, b], normalise=False))
    assert raw["d1"] > raw["d2"]
