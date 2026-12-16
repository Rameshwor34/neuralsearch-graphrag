"""Cached vectors are only reused for the exact model, revision and texts."""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from neuralsearch import models
from neuralsearch.dense.encoder import Encoder

COMMIT_A = "a" * 40
COMMIT_B = "b" * 40


class CountingEncoder(Encoder):
    """An Encoder whose passages encode to their length, with no model."""

    def __init__(self, tmp_path, revision=COMMIT_A, **kwargs):
        super().__init__(cache_dir=tmp_path, show_progress=False, revision=revision, **kwargs)
        self.calls = 0

    def encode_passages(self, passages, batch_size=None):
        self.calls += 1
        out = np.zeros((len(passages), self.dim), dtype=np.float32)
        for row, text in enumerate(passages):
            out[row, 0] = len(text)
        return out


def test_same_texts_reuse_the_cache(tmp_path):
    first = CountingEncoder(tmp_path)
    vectors = first.encode_corpus_cached("ds", ["alpha", "beta"])
    second = CountingEncoder(tmp_path)
    again = second.encode_corpus_cached("ds", ["alpha", "beta"], expected_count=2)
    assert second.calls == 0
    np.testing.assert_array_equal(vectors, again)
    meta = json.loads(first.cache_path("ds").with_suffix(".json").read_text())
    assert meta["revision"] == COMMIT_A
    assert meta["count"] == 2
    assert len(meta["corpus_sha256"]) == 64


def test_edited_text_with_the_same_count_is_re_encoded(tmp_path, caplog):
    CountingEncoder(tmp_path).encode_corpus_cached("ds", ["alpha", "beta"])
    edited = CountingEncoder(tmp_path)
    with caplog.at_level(logging.INFO, logger="neuralsearch.dense.encoder"):
        vectors = edited.encode_corpus_cached("ds", ["alpha", "betamax"])
    assert edited.calls == 1
    assert vectors[1, 0] == len("betamax")
    assert "corpus_sha256" in caplog.text


def test_a_new_model_revision_is_re_encoded(tmp_path):
    CountingEncoder(tmp_path).encode_corpus_cached("ds", ["alpha"])
    moved = CountingEncoder(tmp_path, revision=COMMIT_B)
    moved.encode_corpus_cached("ds", ["alpha"])
    assert moved.calls == 1


def test_a_cache_from_an_older_version_is_rebuilt(tmp_path):
    enc = CountingEncoder(tmp_path)
    path = enc.cache_path("ds")
    path.parent.mkdir(parents=True)
    np.save(path, np.ones((1, enc.dim), dtype=np.float32))
    path.with_suffix(".sha").write_text("old marker")
    vectors = enc.encode_corpus_cached("ds", ["alpha"])
    assert enc.calls == 1
    assert vectors[0, 0] == len("alpha")
    assert not path.with_suffix(".sha").exists()
    assert path.with_suffix(".json").exists()


def test_a_truncated_vector_file_is_rebuilt(tmp_path):
    enc = CountingEncoder(tmp_path)
    enc.encode_corpus_cached("ds", ["alpha", "beta"])
    np.save(enc.cache_path("ds"), np.ones((1, enc.dim), dtype=np.float32))
    again = CountingEncoder(tmp_path)
    again.encode_corpus_cached("ds", ["alpha", "beta"])
    assert again.calls == 1


def test_expected_count_is_checked_against_the_texts(tmp_path):
    with pytest.raises(ValueError, match="expected 3 passages, got 2"):
        CountingEncoder(tmp_path).encode_corpus_cached("ds", ["a", "b"], expected_count=3)


def test_revision_setting_overrides_the_pin(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALSEARCH_MODEL_REVISION", COMMIT_B)
    assert Encoder(cache_dir=tmp_path).revision == COMMIT_B
    monkeypatch.delenv("NEURALSEARCH_MODEL_REVISION")
    monkeypatch.setitem(models.PINNED_REVISIONS, "BAAI/bge-small-en-v1.5", COMMIT_A)
    assert Encoder(cache_dir=tmp_path).revision == COMMIT_A


def test_resolved_revision_reads_the_hub_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert models.resolved_revision("org/m", COMMIT_A) == COMMIT_A
    assert models.resolved_revision("org/m") == "unresolved:main"
    refs = tmp_path / "models--org--m" / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text(COMMIT_B + "\n")
    assert models.resolved_revision("org/m") == COMMIT_B


def test_pins_are_full_commits_when_set():
    for name, commit in models.PINNED_REVISIONS.items():
        assert commit == "" or (len(commit) == 40 and int(commit, 16) >= 0), name


def test_benchmark_archives_and_default_models_are_pinned():
    from neuralsearch.data.beir import KNOWN_SHA256

    for name in ("scifact", "fiqa", "nfcorpus", "arguana"):
        assert len(KNOWN_SHA256[name]) == 64 and int(KNOWN_SHA256[name], 16) >= 0, name
    assert models.pinned_revision("BAAI/bge-small-en-v1.5")
    assert models.pinned_revision("cross-encoder/ms-marco-MiniLM-L-6-v2")
