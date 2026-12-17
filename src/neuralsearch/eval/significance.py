"""Paired significance tests over per-query metric values.

Two systems run on the same queries give paired samples, so every test here
works on the per-query differences ``b - a``:

* :func:`paired_bootstrap` -- a percentile confidence interval for the mean
  difference, resampling queries with replacement;
* :func:`randomization_test` -- a two-sided paired randomisation (sign-flip)
  test, the test Smucker, Allan and Carterette (CIKM 2007) recommend for IR;
* :func:`holm` -- Holm-Bonferroni correction when several systems are compared
  against one baseline, so "significant" keeps its 5 % meaning across a table.

Everything is seeded and uses only numpy, so the numbers in the README can be
recomputed exactly from the per-query values stored in each result record.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

DEFAULT_SAMPLES = 10_000
DEFAULT_SEED = 42
ALPHA = 0.05


@dataclass(frozen=True)
class Comparison:
    """System ``b`` against baseline ``a`` on one metric."""

    baseline: str
    system: str
    metric: str
    queries: int
    mean_a: float
    mean_b: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    wins: int
    losses: int
    ties: int
    p_holm: float | None = None

    @property
    def significant(self) -> bool:
        p = self.p_holm if self.p_holm is not None else self.p_value
        return p < ALPHA

    def as_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["significant"] = self.significant
        return row


def _paired(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError(f"paired samples must have the same length, got {x.shape} and {y.shape}")
    if x.size == 0:
        raise ValueError("no queries to compare")
    return y - x


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    samples: int = DEFAULT_SAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Mean of ``b - a`` and its percentile bootstrap interval."""
    diff = _paired(a, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(samples, diff.size))
    means = diff[idx].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return float(diff.mean()), float(low), float(high)


def randomization_test(
    a: Sequence[float],
    b: Sequence[float],
    samples: int = DEFAULT_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> float:
    """Two-sided p-value of a paired sign-flip randomisation test.

    Under the null hypothesis the label of each pair is exchangeable, so each
    difference keeps its size and gets a random sign. The p-value counts the
    observed statistic as one of the samples (Phipson and Smyth, 2010), so it
    is never zero.
    """
    diff = _paired(a, b)
    observed = abs(diff.mean())
    if not np.any(diff):
        return 1.0
    rng = np.random.default_rng(seed)
    hits = 0
    done = 0
    chunk = 2_000
    while done < samples:
        n = min(chunk, samples - done)
        signs = rng.choice((-1.0, 1.0), size=(n, diff.size))
        stats = np.abs((signs * diff).mean(axis=1))
        hits += int(np.count_nonzero(stats >= observed - 1e-12))
        done += n
    return (hits + 1) / (samples + 1)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        value = min(1.0, (m - rank) * p_values[i])
        running = max(running, value)
        adjusted[i] = running
    return adjusted


def compare(
    baseline: str,
    system: str,
    a: Mapping[str, float],
    b: Mapping[str, float],
    metric: str = "nDCG@10",
    samples: int = DEFAULT_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> Comparison:
    """Compare two systems on the queries both were scored on."""
    qids = sorted(set(a) & set(b))
    if not qids:
        raise ValueError(f"{baseline} and {system} share no queries")
    xa = [a[q] for q in qids]
    xb = [b[q] for q in qids]
    delta, low, high = paired_bootstrap(xa, xb, samples=samples, seed=seed)
    p = randomization_test(xa, xb, samples=samples, seed=seed)
    diff = np.asarray(xb) - np.asarray(xa)
    return Comparison(
        baseline=baseline,
        system=system,
        metric=metric,
        queries=len(qids),
        mean_a=float(np.mean(xa)),
        mean_b=float(np.mean(xb)),
        delta=delta,
        ci_low=low,
        ci_high=high,
        p_value=p,
        wins=int(np.count_nonzero(diff > 1e-12)),
        losses=int(np.count_nonzero(diff < -1e-12)),
        ties=int(np.count_nonzero(np.abs(diff) <= 1e-12)),
    )


def per_query_from_record(record: Mapping[str, Any], metric: str) -> dict[str, float]:
    """``{qid: value}`` for one metric from a saved result record."""
    stored = record.get("per_query")
    if not stored or metric not in stored:
        raise KeyError(
            f"record {record.get('config')!r} has no per-query {metric}; "
            "re-run it with this version of the benchmark"
        )
    return dict(zip(stored["qids"], stored[metric], strict=True))


def compare_records(
    records: Sequence[Mapping[str, Any]],
    baseline: str,
    metric: str = "nDCG@10",
    samples: int = DEFAULT_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> list[Comparison]:
    """Every record against the baseline config, Holm-corrected together.

    Records without per-query values (older runs) are skipped.
    """
    by_config = {str(r["config"]): r for r in records if r.get("per_query")}
    if baseline not in by_config:
        raise KeyError(f"baseline {baseline!r} has no per-query values")
    base = per_query_from_record(by_config[baseline], metric)
    raw = [
        compare(baseline, name, base, per_query_from_record(rec, metric), metric, samples, seed)
        for name, rec in sorted(by_config.items())
        if name != baseline
    ]
    adjusted = holm([c.p_value for c in raw])
    return [Comparison(**{**asdict(c), "p_holm": p}) for c, p in zip(raw, adjusted, strict=True)]
