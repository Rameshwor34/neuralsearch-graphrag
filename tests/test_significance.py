"""Paired significance tests: known cases, symmetry, Holm and record handling."""

from __future__ import annotations

import numpy as np
import pytest

from neuralsearch.eval.metrics import compact_per_query, evaluate, per_query_metrics
from neuralsearch.eval.significance import (
    compare,
    compare_records,
    holm,
    paired_bootstrap,
    per_query_from_record,
    randomization_test,
)


def test_identical_systems_are_never_different():
    a = [0.1, 0.5, 0.9, 0.3]
    assert randomization_test(a, a) == 1.0
    delta, low, high = paired_bootstrap(a, a)
    assert delta == low == high == 0.0


def test_a_consistent_gain_is_significant():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.2, 0.6, size=300)
    b = a + 0.05 + rng.normal(0, 0.02, size=300)
    p = randomization_test(a, b)
    delta, low, high = paired_bootstrap(a, b)
    assert p < 0.001
    assert 0.04 < low < delta < high < 0.06


def test_noise_is_not_significant():
    rng = np.random.default_rng(1)
    a = rng.uniform(0, 1, size=200)
    b = a + rng.normal(0, 0.2, size=200)
    b -= b.mean() - a.mean()  # same mean, different per-query values
    assert randomization_test(a, b) > 0.5
    _, low, high = paired_bootstrap(a, b)
    assert low < 0 < high


def test_randomization_is_symmetric_and_seeded():
    rng = np.random.default_rng(2)
    a, b = rng.uniform(size=50), rng.uniform(size=50)
    assert randomization_test(a, b) == randomization_test(b, a)
    assert randomization_test(a, b, seed=7) == randomization_test(a, b, seed=7)


def test_exact_small_case_matches_enumeration():
    # Four non-zero differences: 2**4 sign patterns, 2 of them as extreme as
    # the observed all-positive one, so the exact p-value is 2/16.
    a = [0.0, 0.0, 0.0, 0.0]
    b = [0.1, 0.2, 0.3, 0.4]
    p = randomization_test(a, b, samples=200_000, seed=3)
    assert p == pytest.approx(2 / 16, abs=0.005)


def test_unequal_lengths_are_refused():
    with pytest.raises(ValueError):
        randomization_test([0.1, 0.2], [0.1])
    with pytest.raises(ValueError):
        paired_bootstrap([], [])


def test_holm_matches_the_textbook_example():
    # p = 0.01, 0.04, 0.03 with m = 3: 0.03, 0.06, 0.06 (monotone in rank).
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([]) == []
    assert holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])


def test_compare_uses_only_shared_queries_and_counts_wins():
    a = {"q1": 0.5, "q2": 0.5, "q3": 0.5, "q4": 0.5}
    b = {"q1": 0.6, "q2": 0.4, "q3": 0.5, "q9": 1.0}
    result = compare("base", "sys", a, b)
    assert result.queries == 3
    assert (result.wins, result.losses, result.ties) == (1, 1, 1)
    assert result.delta == pytest.approx(0.0)
    assert not result.significant


def _record(config, run, qrels):
    return {
        "config": config,
        "metrics": evaluate(run, qrels),
        "per_query": compact_per_query(per_query_metrics(run, qrels)),
    }


def test_records_round_trip_and_holm_is_applied():
    qrels = {f"q{i}": {f"d{i}": 1} for i in range(40)}
    good = {f"q{i}": {f"d{i}": 2.0, "x": 1.0} for i in range(40)}
    bad = {f"q{i}": {"x": 2.0, f"d{i}": 1.0} for i in range(40)}
    same = {f"q{i}": {"x": 2.0, f"d{i}": 1.0} for i in range(40)}
    records = [
        _record("good", good, qrels),
        _record("bad", bad, qrels),
        _record("same", same, qrels),
    ]
    values = per_query_from_record(records[0], "nDCG@10")
    assert values["q3"] == 1.0
    assert per_query_from_record(records[1], "Recall@2")["q3"] == 1.0

    out = {c.system: c for c in compare_records(records, baseline="bad")}
    assert set(out) == {"good", "same"}
    assert out["good"].significant and out["good"].delta > 0
    assert out["good"].p_holm is not None and out["good"].p_holm >= out["good"].p_value
    assert not out["same"].significant


def test_old_records_without_per_query_values_are_skipped():
    qrels = {"q1": {"d1": 1}}
    run = {"q1": {"d1": 1.0}}
    records = [_record("new", run, qrels), {"config": "old", "metrics": {"nDCG@10": 0.5}}]
    with pytest.raises(KeyError):
        per_query_from_record(records[1], "nDCG@10")
    with pytest.raises(KeyError):
        compare_records(records, baseline="old")
    assert compare_records(records, baseline="new") == []


def test_evaluate_reports_multihop_recall_cutoffs():
    qrels = {"q": {"a": 1, "b": 1}}
    run = {"q": {"a": 3.0, "x": 2.0, "b": 1.0}}
    metrics = evaluate(run, qrels)
    assert metrics["Recall@2"] == 0.5
    assert metrics["Recall@5"] == 1.0
