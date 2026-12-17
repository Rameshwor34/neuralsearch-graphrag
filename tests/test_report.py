"""Report generation tests: table rendering from saved records."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import report  # noqa: E402


def make_record(config: str, ndcg: float) -> dict:
    return {
        "config": config,
        "dataset": "scifact",
        "metrics": {"nDCG@10": ndcg, "Recall@100": 0.9, "MRR@10": 0.8, "P@10": 0.5},
        "latency": {"p95_ms": 12.5, "qps": 80.0},
        "index": {"size_bytes": 1_000_000, "build_time_s": 1.5},
        "provenance": {"git_sha": "abc123", "seed": 42, "hardware": {"gpu": "none"}},
    }


def test_load_records_sorts_and_skips_extras(tmp_path):
    (tmp_path / "bm25.json").write_text(json.dumps(make_record("bm25", 0.5)), encoding="utf-8")
    (tmp_path / "dense.json").write_text(json.dumps(make_record("dense", 0.7)), encoding="utf-8")
    (tmp_path / "hnsw_sweep.json").write_text(json.dumps({"results": []}), encoding="utf-8")

    records = report.load_records(tmp_path)
    assert [r["config"] for r in records] == ["dense", "bm25"]


def test_main_table_contains_metrics():
    table = report.main_table([make_record("bm25", 0.5123)], "scifact")
    assert "| bm25 | 0.5123 |" in table
    assert "### scifact" in table
    assert "p95 (ms)" in table


def test_sweep_table_renders_rows():
    sweep = {
        "dataset": "scifact",
        "config": {"M": 32, "ef_construction": 200, "vectors": 1000},
        "results": [
            {
                "backend": "own-hnsw-python",
                "ef_search": 40,
                "recall": 0.95,
                "qps": 100.0,
                "build_time_s": 2.0,
                "size_bytes": 2_000_000,
                "queries": 50,
            }
        ],
    }
    table = report.sweep_table(sweep)
    assert "own-hnsw-python" in table
    assert "| 40 | 0.9500 |" in table


def test_ablation_table_sections():
    ablation = {
        "dataset": "scifact",
        "rrf_k": [{"k": 60, "nDCG@10": 0.61}],
        "rerank_depth": [{"depth": 50, "nDCG@10": 0.63}],
    }
    text = report.ablation_table(ablation)
    assert "RRF k" in text and "Rerank depth" in text


@pytest.mark.parametrize("name", ["recall_qps.png", "ablation.png"])
def test_plots_are_written_when_matplotlib_exists(name, tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / name
    if name == "recall_qps.png":
        ok = report.plot_sweep(
            [
                {
                    "dataset": "scifact",
                    "results": [
                        {
                            "backend": "own-hnsw-python",
                            "qps": 100.0,
                            "recall": 0.95,
                            "ef_search": 40,
                        }
                    ],
                }
            ],
            out,
        )
    else:
        ok = report.plot_ablation(
            [{"dataset": "scifact", "rrf_k": [{"k": 60, "nDCG@10": 0.6}], "rerank_depth": []}], out
        )
    assert ok
    assert out.exists()


def _with_per_query(record: dict, values: list[float]) -> dict:
    qids = [f"q{i}" for i in range(len(values))]
    record["per_query"] = {"qids": qids, "nDCG@10": values}
    record["metrics"]["nDCG@10"] = sum(values) / len(values)
    record["metrics"]["Recall@2"] = 0.4
    record["metrics"]["Recall@5"] = 0.6
    return record


def test_significance_marks_a_clearly_worse_config():
    best = _with_per_query(make_record("dense", 0), [1.0] * 30)
    worse = _with_per_query(make_record("bm25", 0), [0.0] * 30)
    tied = _with_per_query(make_record("hybrid", 0), [1.0] * 29 + [0.9])
    comparisons = report.significance([worse, best, tied])
    assert {c.baseline for c in comparisons} == {"dense"}
    table = report.significance_table(comparisons)
    assert "| bm25 | -1.0000 |" in table and table.splitlines()[-1].endswith("| ✗ |")
    assert "| hybrid | -0.0033 |" in table
    assert "| = |" in table
    assert "Recall@2" in report.multihop_table([best, worse])


def test_significance_needs_two_records_with_per_query_values():
    assert report.significance([make_record("bm25", 0.5), make_record("dense", 0.6)]) == []
    assert report.significance_table([]) == ""
    assert report.multihop_table([make_record("bm25", 0.5)]) == ""
