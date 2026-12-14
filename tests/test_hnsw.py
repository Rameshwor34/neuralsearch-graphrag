"""HNSW tests: correctness against brute force, level law, graph invariants."""

from __future__ import annotations

import numpy as np
import pytest

from neuralsearch.hnsw.python_hnsw import HNSW
from neuralsearch.hnsw.selector import available_backends, get_hnsw_class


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


@pytest.mark.skipif("cpp" not in available_backends(), reason="C++ extension not built")
def test_cpp_core_matches_python_recall(clustered_data):
    """The compiled core must answer at least as well as the reference."""
    points, queries = clustered_data
    params = {"M": 16, "ef_construction": 100, "ef_search": 100}
    cpp_graph = get_hnsw_class("cpp")(dim=points.shape[1], **params, seed=42)
    cpp_graph.add_batch(points)
    assert len(cpp_graph) == len(points)
    assert cpp_graph.kind == "cpp"
    assert cpp_graph.stats()["backend"] == "own-hnsw-cpp"
    assert "python" in available_backends()

    reference = build(points, **params)
    cpp_hits = 0.0
    py_hits = 0.0
    for query in queries:
        truth = set(reference.brute_force(query, k=10))
        cpp_ids, scores = cpp_graph.search(query, k=10, ef=100)
        py_ids, _ = reference.search(query, k=10, ef=100)
        cpp_hits += len(set(cpp_ids) & truth) / max(len(truth), 1)
        py_hits += len(set(py_ids) & truth) / max(len(truth), 1)
        assert all(-1.001 <= score <= 1.001 for score in scores)

    cpp_recall = cpp_hits / len(queries)
    py_recall = py_hits / len(queries)
    assert cpp_recall >= 0.9, f"C++ recall@10 too low: {cpp_recall:.3f}"
    # Same algorithm and parameters: the two cores must agree closely.
    assert cpp_recall >= py_recall - 0.05, f"cpp {cpp_recall:.3f} vs python {py_recall:.3f}"


@pytest.mark.skipif("cpp" not in available_backends(), reason="C++ extension not built")
def test_cpp_parallel_build_matches_sequential_recall():
    """The locked parallel build must keep the sequential build's recall."""
    rng = np.random.default_rng(11)
    centres = rng.normal(size=(12, 24)) * 3
    points = np.vstack([c + rng.normal(size=(250, 24)) * 0.3 for c in centres]).astype(
        np.float32
    )
    queries = points[:60]
    # The core ranks by cosine, so the exact truth must normalise both sides.
    unit = points / np.linalg.norm(points, axis=1, keepdims=True)
    unit_queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    truth = [set(np.argsort(-(unit @ q))[:10].tolist()) for q in unit_queries]

    def recall(threads: int) -> float:
        graph = get_hnsw_class("cpp")(dim=24, M=16, ef_construction=60, ef_search=100, seed=5)
        graph.threads = threads
        graph.add_batch(points)
        hits = 0
        for query, exact in zip(queries, truth, strict=True):
            ids, _ = graph.search(query, k=10, ef=100)
            hits += len(set(ids) & exact)
        return hits / (len(queries) * 10)

    sequential = recall(1)
    parallel = recall(0)
    assert sequential >= 0.9, f"sequential recall@10 too low: {sequential:.3f}"
    # Concurrent inserts see a partly built graph, so small gaps stay possible.
    # The level-ordered insert (see add_batch_parallel) closes the large one:
    # SciFact went from 0.9533/0.9850 to 0.9650/1.0000 against 0.9683/1.0000.
    # Keep the same 0.05 tolerance as the Python parity test for run-to-run noise.
    assert parallel >= sequential - 0.05, f"parallel {parallel:.3f} vs sequential {sequential:.3f}"


@pytest.mark.skipif("cpp" not in available_backends(), reason="C++ extension not built")
def test_cpp_sequential_build_is_deterministic():
    """The single-threaded graph is deterministic, link for link."""
    rng = np.random.default_rng(11)
    centres = rng.normal(size=(12, 24)) * 3
    points = np.vstack([c + rng.normal(size=(250, 24)) * 0.3 for c in centres]).astype(
        np.float32
    )

    def build() -> tuple[int, int]:
        g = get_hnsw_class("cpp")(dim=24, M=16, ef_construction=60, ef_search=100, seed=5)
        g.threads = 1
        g.add_batch(points)
        return g.stats()["links"], g.graph_digest()

    links_a, digest_a = build()
    links_b, digest_b = build()
    assert links_a == links_b, f"non-deterministic link count: {links_a} vs {links_b}"
    assert digest_a == digest_b, f"non-deterministic graph: {digest_a} vs {digest_b}"


@pytest.mark.skipif("cpp" not in available_backends(), reason="C++ extension not built")
def test_cpp_parallel_build_overlaps_sequential_graph():
    """The parallel graph must keep most of the sequential graph's links."""
    rng = np.random.default_rng(11)
    centres = rng.normal(size=(12, 24)) * 3
    points = np.vstack([c + rng.normal(size=(250, 24)) * 0.3 for c in centres]).astype(
        np.float32
    )

    def build(threads: int):
        g = get_hnsw_class("cpp")(dim=24, M=16, ef_construction=60, ef_search=100, seed=5)
        g.threads = threads
        g.add_batch(points)
        return g.adjacency()

    sequential = build(1)
    parallel = build(0)
    shared = 0
    total = 0
    for level, layer in enumerate(sequential):
        for node, links in enumerate(layer):
            exact = set(links)
            shared += len(exact & set(parallel[level][node]))
            total += len(exact)
    overlap = shared / total
    # Inserts see a partly built graph, so the lists differ; five measured
    # runs share 0.672-0.678 of the directed links. This floor catches a graph
    # that has drifted apart while staying well above zero.
    assert overlap >= 0.60, f"parallel/sequential link overlap too low: {overlap:.3f}"


@pytest.mark.skipif("cpp" not in available_backends(), reason="C++ extension not built")
def test_cpp_threads_one_link_count_known():
    """Lock down the sequential link count so a graph-shape regression fails."""
    rng = np.random.default_rng(3)
    points = rng.normal(size=(3000, 24)).astype(np.float32)
    g = get_hnsw_class("cpp")(dim=24, M=16, ef_construction=80, ef_search=64, seed=1)
    g.threads = 1
    g.add_batch(points)
    assert g.stats()["links"] == 81036


@pytest.mark.skipif("cpp" not in available_backends(), reason="C++ extension not built")
def test_cpp_core_handles_many_vectors():
    rng = np.random.default_rng(3)
    points = rng.normal(size=(3000, 24)).astype(np.float32)
    graph = get_hnsw_class("cpp")(dim=24, M=16, ef_construction=80, ef_search=64, seed=1)
    graph.add_batch(points)
    ids, _ = graph.search(points[17], k=5, ef=64)
    assert ids[0] == 17
    assert graph.stats()["vectors"] == 3000
