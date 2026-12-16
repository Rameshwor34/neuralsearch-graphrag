"""Which dense index the API builds, from NEURALSEARCH_DENSE_INDEX."""

from __future__ import annotations

import pytest

from neuralsearch.api import bootstrap
from neuralsearch.api.bootstrap import AUTO_HNSW_MIN_PASSAGES, dense_index_choice


@pytest.fixture
def cpp(monkeypatch):
    def set_backends(*names):
        monkeypatch.setattr("neuralsearch.hnsw.available_backends", lambda: list(names))

    return set_backends


def test_auto_is_exact_for_small_collections(monkeypatch, cpp):
    monkeypatch.delenv("NEURALSEARCH_DENSE_INDEX", raising=False)
    cpp("cpp", "python")
    assert dense_index_choice(AUTO_HNSW_MIN_PASSAGES - 1) == ("flat", {})


def test_auto_uses_the_cpp_hnsw_for_large_collections(monkeypatch, cpp):
    monkeypatch.delenv("NEURALSEARCH_DENSE_INDEX", raising=False)
    cpp("cpp", "python")
    kind, kwargs = dense_index_choice(AUTO_HNSW_MIN_PASSAGES)
    assert kind == "own-hnsw"
    assert kwargs == {"M": 32, "ef_construction": 200, "ef_search": 80, "compiler": "cpp"}


def test_auto_falls_back_to_flat_without_the_cpp_core(monkeypatch, cpp):
    monkeypatch.delenv("NEURALSEARCH_DENSE_INDEX", raising=False)
    cpp("python")
    assert dense_index_choice(10 * AUTO_HNSW_MIN_PASSAGES) == ("flat", {})


def test_forced_index_and_parameters(monkeypatch, cpp):
    cpp("python")
    monkeypatch.setenv("NEURALSEARCH_DENSE_INDEX", "own-hnsw")
    monkeypatch.setenv("NEURALSEARCH_HNSW_EF", "120")
    monkeypatch.setenv("NEURALSEARCH_HNSW_M", "16")
    kind, kwargs = dense_index_choice(10)
    assert kind == "own-hnsw"
    assert kwargs["ef_search"] == 120 and kwargs["M"] == 16 and kwargs["compiler"] == "python"
    monkeypatch.setenv("NEURALSEARCH_DENSE_INDEX", "faiss-flat")
    assert dense_index_choice(10) == ("faiss-flat", {})


def test_unknown_index_is_refused(monkeypatch):
    monkeypatch.setenv("NEURALSEARCH_DENSE_INDEX", "annoy")
    with pytest.raises(ValueError, match="must be one of"):
        dense_index_choice(10)


def test_chosen_index_builds_and_searches(monkeypatch):
    np = pytest.importorskip("numpy")
    from neuralsearch.dense.backends import make_index

    monkeypatch.setenv("NEURALSEARCH_DENSE_INDEX", "own-hnsw")
    kind, kwargs = dense_index_choice(100)
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(100, 16)).astype(np.float32)
    index = make_index(kind, dim=16, **kwargs).build(vectors)
    ids, _ = index.search(vectors[7], k=1)
    assert ids == [7]
    assert bootstrap.AUTO_HNSW_MIN_PASSAGES == AUTO_HNSW_MIN_PASSAGES
