"""Shared fixtures: a tiny in-memory BEIR-like dataset, no network needed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

CORPUS = {
    "d1": {
        "title": "Aspirin and heart disease",
        "text": "Aspirin reduces the risk of heart attack.",
    },
    "d2": {
        "title": "Statins",
        "text": "Statins lower cholesterol and reduce cardiovascular events.",
    },
    "d3": {"title": "Exercise", "text": "Regular exercise improves cardiovascular health."},
    "d4": {"title": "Coffee", "text": "Coffee consumption has no clear effect on heart disease."},
    "d5": {"title": "Sleep", "text": "Short sleep is associated with higher blood pressure."},
}

QUERIES = {
    "q1": "does aspirin reduce heart attack risk",
    "q2": "cholesterol lowering drugs",
    "q3": "sleep and blood pressure",
}

QRELS = {
    "q1": {"d1": 1, "d4": 1},
    "q2": {"d2": 2},
    "q3": {"d5": 1},
}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


@pytest.fixture()
def tiny_beir(tmp_path: Path) -> Path:
    """Write a miniature BEIR dataset to disk and return its folder."""
    root = tmp_path / "beir" / "tiny"
    (root / "qrels").mkdir(parents=True)
    write_jsonl(
        root / "corpus.jsonl",
        [{"_id": k, **v} for k, v in CORPUS.items()],
    )
    write_jsonl(
        root / "queries.jsonl",
        [{"_id": k, "text": v} for k, v in QUERIES.items()],
    )
    lines = ["query-id\tcorpus-id\tscore"]
    for qid, rows in QRELS.items():
        for did, rel in rows.items():
            lines.append(f"{qid}\t{did}\t{rel}")
    (root / "qrels" / "test.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


@pytest.fixture()
def tiny_dataset(tiny_beir: Path):
    from neuralsearch.data.beir import load_beir

    return load_beir("tiny", data_dir=tiny_beir, download=False)


@pytest.fixture()
def tiny_texts():
    return list(CORPUS), [f"{c['title']} {c['text']}" for c in CORPUS.values()]
