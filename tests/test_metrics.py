"""Metric tests: known values, monotonicity and edge cases."""

from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from neuralsearch.eval.metrics import (
    evaluate,
    latency_stats,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    to_trec,
)


def test_ndcg_perfect_ranking_is_one():
    run = {"d2": 9.0, "d1": 5.0}
    qrels = {"d2": 2, "d1": 1}
    assert ndcg_at_k(run, qrels, 10) == pytest.approx(1.0)


def test_ndcg_hand_computed():
    run = {"d1": 3.0, "d3": 1.0}
    qrels = {"d1": 1}
    # relevant doc at rank 1: dcg = 1/log2(2) = 1, idcg = 1
    assert ndcg_at_k(run, qrels, 10) == pytest.approx(1.0)

    run_miss = {"d3": 3.0, "d1": 1.0}
    # relevant doc at rank 2: dcg = 1/log2(3)
    assert ndcg_at_k(run_miss, {"d1": 1}, 10) == pytest.approx(1 / math.log2(3))


def test_recall_and_precision():
    run = {"a": 3.0, "b": 2.0, "c": 1.0}
    qrels = {"a": 1, "c": 1, "z": 1}
    assert recall_at_k(run, qrels, 10) == pytest.approx(2 / 3)
    assert recall_at_k(run, qrels, 1) == pytest.approx(1 / 3)
    assert precision_at_k(run, qrels, 3) == pytest.approx(2 / 3)


def test_mrr_uses_first_relevant():
    run = {"x": 3.0, "y": 2.0, "z": 1.0}
    assert mrr_at_k(run, {"y": 1}, 10) == pytest.approx(0.5)
    assert mrr_at_k(run, {"nope": 1}, 10) == 0.0
    assert mrr_at_k(run, {"z": 1}, 2) == 0.0  # outside the cutoff


def test_evaluate_skips_queries_without_relevant_docs():
    run = {"q1": {"a": 1.0}, "q2": {"b": 1.0}}
    qrels = {"q1": {"a": 1}, "q2": {"b": 0}}
    result = evaluate(run, qrels)
    assert result["queries"] == 1
    assert result["nDCG@10"] == pytest.approx(1.0)


def test_evaluate_reports_all_k_values():
    result = evaluate({"q1": {"a": 1.0}}, {"q1": {"a": 1}}, k_values=(1, 5, 10))
    for k in (1, 5, 10):
        assert f"nDCG@{k}" in result
        assert f"Recall@{k}" in result
        assert f"MRR@{k}" in result
    assert result["P@10"] == pytest.approx(0.1)


def test_percentile_and_latency():
    values = [1.0, 2.0, 3.0, 4.0, 100.0]
    assert percentile(values, 50) == pytest.approx(3.0)
    assert percentile(values, 0) == pytest.approx(1.0)
    assert percentile(values, 100) == pytest.approx(100.0)
    stats = latency_stats(values)
    assert stats["p95_ms"] >= stats["p50_ms"]
    assert stats["qps"] > 0


def test_latency_empty():
    assert latency_stats([])["qps"] == 0.0


def test_to_trec_format():
    text = to_trec({"q1": {"d1": 2.0, "d2": 1.0}}, tag="test")
    lines = text.strip().splitlines()
    assert lines[0].startswith("q1 Q0 d1 1 ")
    assert lines[0].endswith("test")
    assert len(lines) == 2


@given(
    st.lists(
        st.tuples(
            st.text(alphabet="abcdef", min_size=1, max_size=3),
            st.integers(min_value=0, max_value=3),
        ),
        min_size=1,
        max_size=6,
        unique_by=lambda pair: pair[0],
    )
)
def test_ndcg_is_bounded(pairs):
    qrels = dict(pairs)
    run = {doc: float(i) for i, (doc, _) in enumerate(pairs)}
    value = ndcg_at_k(run, qrels, 10)
    assert 0.0 <= value <= 1.0 + 1e-12
