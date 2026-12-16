"""SPLADE sparse-matrix retrieval tests with a deterministic stub encoder."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from neuralsearch.lexical.splade import SpladeEncoder, SpladeRetriever, sparse_rows_to_csr


def _matrix(rows, vocab_size=8):
    return sparse_rows_to_csr(rows, vocab_size)


class _FakeEncoder:
    hf_name = "fake/splade"
    device = "cpu"
    max_length = 32

    def __init__(self, query_vectors):
        self.query_vectors = query_vectors
        self.calls = 0

    def encode_query(self, query):
        self.calls += 1
        return _matrix([self.query_vectors.get(query, {})], vocab_size=8)


def test_sparse_rows_to_csr_packs_weights_and_validates_ids():
    matrix = _matrix([{1: 0.5, 3: 2.0}, [(0, 1.0), (3, 0.0)]])
    assert matrix.shape == (2, 8)
    assert matrix[0, 1] == pytest.approx(0.5, abs=1e-6)
    assert matrix[0, 3] == pytest.approx(2.0, abs=1e-6)
    assert matrix[1, 0] == pytest.approx(1.0, abs=1e-6)
    assert matrix[1, 3] == 0.0
    assert matrix.nnz == 3
    with pytest.raises(ValueError):
        _matrix([{9: 1.0}])


def test_splade_retriever_ranks_by_sparse_dot_product():
    docs = _matrix([{1: 1.0, 2: 0.5}, {2: 2.0}, {3: 1.0}])
    encoder = _FakeEncoder({"heart": {1: 1.0, 2: 1.0}})
    retriever = SpladeRetriever(encoder, ["d1", "d2", "d3"], docs)
    hits = retriever.search("heart", k=3)
    assert [doc for doc, _ in hits] == ["d2", "d1"]
    assert hits[0][1] == pytest.approx(2.0, abs=1e-6)
    assert hits[1][1] == pytest.approx(1.5, abs=1e-6)
    assert retriever.search("heart", k=1) == [hits[0]]


def test_splade_encoder_pools_relu_log1p_and_masks_padding():
    torch = pytest.importorskip("torch")

    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float32)

    class _Tokenizer:
        def __call__(self, chunk, **kwargs):
            assert kwargs["truncation"] is True and kwargs["padding"] is True
            return {"attention_mask": mask[: len(chunk)]}

    class _Model:
        config = SimpleNamespace(vocab_size=4)

        def __call__(self, attention_mask, **kwargs):
            logits = torch.tensor(
                [
                    [
                        [-1.0, 1.0, 0.0, 2.0],
                        [0.5, 0.0, 3.0, 0.0],
                        [5.0, 5.0, 5.0, 5.0],
                    ]
                ],
                dtype=torch.float32,
            )
            return SimpleNamespace(logits=logits[: mask.shape[0]])

    encoder = SpladeEncoder()
    encoder._tokenizer = _Tokenizer()
    encoder._model = _Model()
    encoder._device = "cpu"
    matrix = encoder.encode_queries(["aspirin"])
    row = matrix.toarray()[0]
    assert matrix.shape == (1, 4)
    assert row == pytest.approx(
        [np.log1p(0.5), np.log1p(1.0), np.log1p(3.0), np.log1p(2.0)], abs=1e-5
    )


def test_splade_cache_path_keys_model_dataset_and_max_length():
    first = SpladeEncoder(model="org/model-a", max_length=128)
    second = SpladeEncoder(model="org/model-a", max_length=256)
    other = SpladeEncoder(model="org/model-b", max_length=128)
    assert first.cache_path("scifact").name == "scifact-ml128.npz"
    assert second.cache_path("scifact").name == "scifact-ml256.npz"
    assert first.cache_path("scifact") != other.cache_path("scifact")
    assert first.cache_path("scifact").parent.name == "model-a"


COMMIT = "a" * 40  # a full commit resolves without downloading the model


def test_splade_corpus_cache_reuses_matrix_and_build_time(tmp_path, monkeypatch):
    matrix = _matrix([{1: 1.0}], vocab_size=4)
    calls: list[int] = []

    def fake_encode(texts, batch_size=None, progress=False):
        calls.append(1)
        time.sleep(0.01)
        return matrix

    first_encoder = SpladeEncoder(cache_dir=tmp_path, show_progress=False, revision=COMMIT)
    monkeypatch.setattr(first_encoder, "encode_texts", fake_encode)
    first = first_encoder.encode_corpus_cached("ds", ["a"], expected_count=1)
    recorded = first_encoder.last_build_time_s
    assert recorded > 0.0
    assert len(calls) == 1

    second_encoder = SpladeEncoder(cache_dir=tmp_path, show_progress=False, revision=COMMIT)
    monkeypatch.setattr(
        second_encoder,
        "encode_texts",
        lambda *args, **kwargs: pytest.fail("cache miss re-encoded the corpus"),
    )
    second = second_encoder.encode_corpus_cached("ds", ["a"], expected_count=1)
    assert second.shape == first.shape
    assert second[0, 1] == pytest.approx(1.0, abs=1e-6)
    assert second_encoder.last_build_time_s == pytest.approx(recorded, abs=2e-3)
    assert len(calls) == 1


def test_splade_retriever_caches_query_encoding_and_handles_empty():
    docs = _matrix([{1: 1.0}])
    encoder = _FakeEncoder({"known": {1: 1.0}})
    retriever = SpladeRetriever(encoder, ["d1"], docs)
    assert retriever.search("known")[0][0] == "d1"
    assert retriever.search("known")[0][0] == "d1"
    assert encoder.calls == 1
    assert retriever.search("unknown") == []
    assert retriever.search("", k=0) == []


def test_splade_retriever_validates_shape_and_reports_stats():
    docs = _matrix([{1: 1.0}, {2: 1.0}])
    encoder = _FakeEncoder({})
    with pytest.raises(ValueError):
        SpladeRetriever(encoder, ["d1"], docs)
    retriever = SpladeRetriever(encoder, ["d1", "d2"], docs, label="splade-test", build_time_s=1.25)
    stats = retriever.stats()
    assert retriever.name == "splade-test"
    assert stats["backend"] == "splade"
    assert stats["model"] == "fake/splade"
    assert stats["vocab_size"] == 8
    assert stats["documents"] == 2
    assert stats["nonzeros"] == 2
    assert stats["avg_terms_per_doc"] == 1.0
    assert stats["build_time_s"] == 1.25
    assert stats["size_bytes"] > 0
    assert np.isfinite(stats["avg_terms_per_doc"])
