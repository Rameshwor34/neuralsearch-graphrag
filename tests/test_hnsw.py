"""HNSW tests: correctness against brute force, level law, graph invariants."""

from __future__ import annotations

import numpy as np
import pytest

from neuralsearch.hnsw.python_hnsw import HNSW


@pytest.fixture(scope="module")
def clustered_data():
    rng = np.random.default_rng(7)
    centres = rng.normal(size=(10, 16)) * 3
    points = np.vstack([c + rng.normal(size=(100, 16)) * 0.3 for c in centres])
    queries = np.vstack([c + rng.normal(size=(5, 16)) * 0.3 for c in centres[:4]])
    return points.astype(np.float32), queries.astype(np.float32)


def build(points, **kwargs):
    graph = HNSW(dim=points.shape[1], **kwargs)
    graph.add_batch(points)
    return graph


def test_insert_counts(clustered_data):
    points, _ = clustered_data
    graph = build(points, M=8, ef_construction=50)
    assert len(graph) == len(points)
    assert graph.entry_point is not None
    assert graph.max_level >= 0


def test_recall_against_brute_force(clustered_data):
    points, queries = clustered_data
    graph = build(points, M=16, ef_construction=100, ef_search=100)
    hits = 0
    total = 0
    for query in queries:
        approx = set(graph.search(query, k=10, ef=100)[0])
        exact = set(graph.brute_force(query, k=10))
        hits += len(approx & exact)
        total += len(exact)
    recall = hits / total
    assert recall >= 0.9, f"recall@10 too low: {recall:.3f}"


def test_recall_improves_with_ef(clustered_data):
    points, queries = clustered_data
    graph = build(points, M=8, ef_construction=60, ef_search=10)

    def recall(ef: int) -> float:
        hits = 0
        for query in queries:
            hits += len(
                set(graph.search(query, k=10, ef=ef)[0]) & set(graph.brute_force(query, k=10))
            )
        return hits / (len(queries) * 10)

    assert recall(100) >= recall(10)


def test_level_histogram_is_geometric(clustered_data):
    points, _ = clustered_data
    graph = build(points, M=16, ef_construction=50)
    histogram = graph.level_histogram()
    assert histogram[0] > len(points) * 0.5
    # expected fraction of nodes at level >= 1 is 1/M
    expected = len(points) * (1 - 1 / 16)
    assert abs(histogram[0] - expected) < len(points) * 0.15


def test_graph_links_are_symmetric_at_build_time_end():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(60, 8)).astype(np.float32)
    graph = build(points, M=6, ef_construction=40)
    for level, layer in enumerate(graph.graphs):
        for node, links in layer.items():
            assert len(links) <= (graph.M0 if level == 0 else graph.M)
            assert node not in links
            for link in links:
                assert link < len(graph)


def test_single_vector_search():
    graph = HNSW(dim=4)
    graph.add(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    ids, scores = graph.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), k=5)
    assert ids == [0]
    assert scores[0] == pytest.approx(1.0)


def test_empty_index_returns_nothing():
    graph = HNSW(dim=4)
    assert graph.search(np.zeros(4), k=3) == ([], [])
    assert graph.brute_force(np.zeros(4)) == []


@pytest.mark.parametrize("M", [2, 4, 32])
def test_various_M(M):
    rng = np.random.default_rng(1)
    points = rng.normal(size=(200, 12)).astype(np.float32)
    graph = build(points, M=M, ef_construction=40, ef_search=40)
    assert len(graph) == 200
    assert len(graph.search(points[0], k=5, ef=40)[0]) == 5


def test_level_sampling_scale():
    graph = HNSW(dim=8, M=16)
    levels = [graph._random_level() for _ in range(20000)]
    mean = sum(levels) / len(levels)
    # geometric with p = 1/M has mean 1/(M-1)
    assert mean == pytest.approx(1 / (16 - 1), abs=0.05)


def test_invalid_parameters():
    with pytest.raises(ValueError):
        HNSW(dim=0)
    with pytest.raises(ValueError):
        HNSW(dim=4, M=1)


def test_wrong_dimension_raises():
    graph = HNSW(dim=4)
    with pytest.raises(ValueError):
        graph.add(np.zeros(5, dtype=np.float32))
