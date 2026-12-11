"""BEIR loader tests against a local fixture (no network)."""

from __future__ import annotations

from neuralsearch.data.beir import load_beir


def test_loads_corpus_queries_and_qrels(tiny_dataset):
    assert len(tiny_dataset.corpus) == 5
    assert len(tiny_dataset.queries) == 3
    assert tiny_dataset.qrels["q2"] == {"d2": 2}
    assert tiny_dataset.split == "test"


def test_text_prepends_title(tiny_dataset):
    assert tiny_dataset.text("d1").startswith("Aspirin and heart disease")
    ids, texts = tiny_dataset.corpus_texts()
    assert len(ids) == len(texts)
    assert ids[0] == "d1"


def test_filtered_qrels_drops_missing_documents(tiny_dataset):
    filtered = tiny_dataset.filtered_qrels()
    assert "d2" in filtered["q2"]


def test_summary_fields(tiny_dataset):
    summary = tiny_dataset.summary()
    assert summary["documents"] == 5
    assert summary["judged_pairs"] == 4


def test_missing_dataset_raises(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        load_beir("does-not-exist", data_dir=tmp_path, download=False)
