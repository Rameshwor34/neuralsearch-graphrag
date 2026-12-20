"""Tests for the ColBERT late-interaction retriever.

Uses synthetic normalised token embeddings so no model download is needed.
"""

from __future__ import annotations

import numpy as np
import pytest

from neuralsearch.dense.colbert import ColBERTEncoder, ColBERTIndex, ColBERTRetriever


class _FakeEncoder:
    """Deterministic token embeddings for synthetic queries and passages."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.name = "fake-colbert"
        self.device = "cpu"

    def encode_query_tokens(self, text: str) -> np.ndarray:
        # Two query tokens: [1,0,0,0] and [0,1,0,0]
        return np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)

    def encode_passage_tokens(self, passages: list[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for _ in passages:
            out.append(np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32))
        return out


def _make_index() -> ColBERTIndex:
    # passage a: both tokens match the query tokens -> MaxSim 2
    # passage b: only first token matches -> MaxSim 1
    # passage c: neither matches well -> MaxSim 0
    embeddings = [
        np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32),
    ]
    index = ColBERTIndex()
    index.build(embeddings, ["a", "b", "c"])
    return index


def test_colbert_maxsim_ranks_best_passage_first() -> None:
    index = _make_index()
    query = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    hits = index.search_vector(query, k=10)
    assert [h[0] for h in hits] == [0, 1, 2]
    assert hits[0][1] == pytest.approx(2.0)
    assert hits[1][1] == pytest.approx(1.0)
    assert hits[2][1] == pytest.approx(0.0)


def test_colbert_respects_k() -> None:
    index = _make_index()
    query = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    hits = index.search_vector(query, k=1)
    assert len(hits) == 1
    assert hits[0][0] == 0


def test_colbert_skips_dead_passages() -> None:
    index = _make_index()
    index.remove(["a"])
    query = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    hits = index.search_vector(query, k=10)
    assert [h[0] for h in hits] == [1, 2]


def test_colbert_compact_drops_dead() -> None:
    index = _make_index()
    index.remove(["a"])
    assert index.compact() == 1
    assert index.corpus_ids == ["b", "c"]
    query = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    hits = index.search_vector(query, k=10)
    assert [h[0] for h in hits] == [0, 1]


def test_colbert_retriever_returns_doc_ids() -> None:
    encoder = _FakeEncoder()
    retriever = ColBERTRetriever(
        encoder, ["d1", "d2"], encoder.encode_passage_tokens(["d1", "d2"]), label="colbert"
    )
    assert retriever.name == "colbert"
    hits = retriever.search("anything", k=5)
    assert [doc_id for doc_id, _ in hits] == ["d1", "d2"]
    assert all(score == pytest.approx(2.0) for _, score in hits)


def test_colbert_stats() -> None:
    index = _make_index()
    stats = index.stats()
    assert stats["backend"] == "colbert"
    assert stats["passages"] == 3
    assert stats["dim"] == 4


def test_colbert_add_records_offsets_per_passage() -> None:
    index = ColBERTIndex()
    index.build(
        [np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)],
        ["a"],
    )
    index.add(
        [
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        ],
        ["b", "c"],
    )
    assert index.corpus_ids == ["a", "b", "c"]
    assert index.offsets is not None
    assert index.offsets.tolist() == [0, 2, 3, 5]
    query = np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    hits = index.search_vector(query, k=3)
    assert hits[0][0] == 2
    assert hits[0][1] == pytest.approx(1.0)


def test_colbert_add_replaces_existing_id() -> None:
    encoder = _FakeEncoder()
    retriever = ColBERTRetriever(encoder, ["d1", "d2"], encoder.encode_passage_tokens(["d1", "d2"]))
    retriever.add(
        ["d2"],
        [np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32)],
    )
    hits = retriever.search("anything", k=5)
    assert [doc_id for doc_id, _ in hits] == ["d1", "d2"]
    assert hits[0][1] == pytest.approx(2.0)
    assert hits[1][1] == pytest.approx(0.0)


def test_colbert_encoder_default_model() -> None:
    encoder = ColBERTEncoder(model="bge-small-en-v1.5")
    assert encoder.name == "bge-small-en-v1.5"
