"""Vector index tests: exactness of flat search, self-consistency of ANN."""

from __future__ import annotations

import numpy as np
import pytest

from neuralsearch.dense.backends import FlatIndex, OwnHNSWIndex, available_index_kinds, make_index


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    vectors = rng.normal(size=(300, 24)).astype(np.float32)
    queries = rng.normal(size=(5, 24)).astype(np.float32)
    return vectors, queries


def test_flat_index_matches_numpy(data):
    vectors, queries = data
    index = FlatIndex(dim=24).build(vectors)
    normalised = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    query = queries[0] / np.linalg.norm(queries[0])
    expected = np.argsort(-(normalised @ query))[:5].tolist()
    ids, _ = index.search(queries[0], k=5)
    assert ids == expected


def test_flat_index_scores_are_descending(data):
    vectors, queries = data
    index = FlatIndex(dim=24).build(vectors)
    _, scores = index.search(queries[1], k=10)
    assert scores == sorted(scores, reverse=True)


def test_self_search_returns_the_document(data):
    vectors, _ = data
    index = FlatIndex(dim=24).build(vectors)
    ids, scores = index.search(vectors[7], k=1)
    assert ids == [7]
    assert scores[0] == pytest.approx(1.0, abs=1e-5)


def test_own_hnsw_index_finds_near_duplicates(data):
    vectors, _ = data
    index = OwnHNSWIndex(dim=24, M=16, ef_construction=100, ef_search=100).build(vectors)
    ids, _ = index.search(vectors[42], k=5)
    assert 42 in ids


def test_build_records_time_and_size(data):
    vectors, _ = data
    index = FlatIndex(dim=24).build(vectors)
    assert index.build_time_s >= 0
    assert index.stats()["size_bytes"] > 0
    assert index.stats()["vectors"] == len(vectors)


def test_wrong_dimension_raises(data):
    vectors, _ = data
    with pytest.raises(ValueError):
        FlatIndex(dim=8).build(vectors)


def test_registry_and_availability(data):
    assert "flat" in available_index_kinds()
    assert "own-hnsw" in available_index_kinds()
    with pytest.raises(ValueError):
        make_index("does-not-exist", dim=4)


def test_search_batch_shape(data):
    vectors, queries = data
    index = FlatIndex(dim=24).build(vectors)
    results = index.search_batch(queries, k=3, progress=False)
    assert len(results) == len(queries)
    assert all(len(row) == 3 for row in results)
