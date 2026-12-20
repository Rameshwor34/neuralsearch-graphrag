"""Tests for the experiment registry."""

from __future__ import annotations

import json
from pathlib import Path

from neuralsearch.experiment import ExperimentRegistry


def test_create_add_result_and_reopen(tmp_path: Path) -> None:
    registry = ExperimentRegistry(tmp_path)
    experiment = registry.create(
        "scifact-hybrid",
        config={"MODEL": "bge-small-en-v1.5"},
        notes="first run",
        capture_settings=False,
    )
    assert experiment.version == 1
    assert experiment.status == "open"
    assert registry.names() == ["scifact-hybrid"]

    record = {
        "config": "hybrid:0.5",
        "dataset": "scifact",
        "metrics": {"nDCG@10": 0.71},
        "provenance": {"git_sha": "abc123"},
    }
    registry.add_result("scifact-hybrid", record)
    loaded = registry.get("scifact-hybrid")
    assert len(loaded.results) == 1
    entry = loaded.results[0]
    dest = Path(entry["path"])
    assert dest.exists()
    assert dest.name == "scifact-hybrid_0.5.json"
    assert json.loads(dest.read_text(encoding="utf-8")) == record
    assert entry["metrics"] == {"nDCG@10": 0.71}

    version_two = registry.create("scifact-hybrid", capture_settings=False)
    assert version_two.version == 2
    closed = registry.close("scifact-hybrid")
    assert closed.status == "closed"
