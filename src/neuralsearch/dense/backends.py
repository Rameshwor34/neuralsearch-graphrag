"""Vector index backends behind one interface.

All indexes work on L2-normalised float32 vectors, so inner product equals
cosine similarity. Implementations:

* ``flat``      -- numpy brute force, exact, the recall reference;
* ``faiss-flat``-- FAISS ``IndexFlatIP``, exact;
* ``faiss-hnsw``-- FAISS HNSW, approximate;
* ``hnswlib``   -- hnswlib, approximate, the reference implementation;
* ``own-hnsw``  -- our own HNSW (Python or C++ core).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np


def _l2_normalise(vectors: np.ndarray) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class VectorIndex(ABC):
    """Common interface for every approximate/exact vector index."""

    backend = "base"

    def __init__(self, dim: int) -> None:
        self.dim = int(dim)
        self.build_time_s: float = 0.0
        self.vectors: np.ndarray | None = None
        self._size_bytes: int = 0

    @abstractmethod
    def _build(self, vectors: np.ndarray) -> None:
        """Build the index from normalised vectors."""

    @abstractmethod
    def _search(self, query: np.ndarray, k: int) -> tuple[list[int], list[float]]:
        """Search one normalised query."""

    def build(self, vectors: np.ndarray) -> VectorIndex:
        matrix = _l2_normalise(vectors)
        if matrix.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {matrix.shape[1]}")
        self.vectors = matrix
        start = time.perf_counter()
        self._build(matrix)
        self.build_time_s = time.perf_counter() - start
        return self

    def add(self, vectors: np.ndarray) -> VectorIndex:
        """Append vectors; their ids continue from the current size.

        Backends that can grow in place (flat, FAISS, hnswlib, our HNSW) do so;
        the default rebuilds over all vectors. Callers serialise ``add`` against
        searches (see ``neuralsearch.api.store``): graph indexes are not safe
        to grow while another thread walks them.
        """
        matrix = _l2_normalise(vectors)
        if matrix.shape[0] == 0:
            return self
        if matrix.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {matrix.shape[1]}")
        if self.vectors is None:
            return self.build(matrix)
        start = len(self.vectors)
        self.vectors = np.vstack([self.vectors, matrix])
        self._add(matrix, start)
        return self

    def _add(self, vectors: np.ndarray, start: int) -> None:
        """Grow the index with ``vectors`` (ids ``start``...); default rebuilds."""
        assert self.vectors is not None
        self._build(self.vectors)

    def search(self, query: np.ndarray, k: int = 10) -> tuple[list[int], list[float]]:
        return self._search(_l2_normalise(query)[0], k)

    def search_batch(
        self, queries: np.ndarray, k: int = 10, progress: bool = True
    ) -> list[list[tuple[int, float]]]:
        matrix = _l2_normalise(queries)
        iterator: Any = matrix
        if progress and len(matrix) > 50:
            from tqdm import tqdm

            iterator = tqdm(matrix, desc=f"{self.backend} search", unit="q", leave=False)
        out: list[list[tuple[int, float]]] = []
        for row in iterator:
            ids, scores = self._search(row, k)
            out.append(list(zip(ids, scores, strict=False)))
        return out

    @property
    def size_bytes(self) -> int:
        return self._size_bytes

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "vectors": int(self.vectors.shape[0]) if self.vectors is not None else 0,
            "dim": self.dim,
            "build_time_s": round(self.build_time_s, 3),
            "size_bytes": self.size_bytes,
        }


class FlatIndex(VectorIndex):
    """Exact inner-product search with numpy (no FAISS needed)."""

    backend = "flat"

    def _build(self, vectors: np.ndarray) -> None:
        self._size_bytes = int(vectors.nbytes)

    def _add(self, vectors: np.ndarray, start: int) -> None:
        assert self.vectors is not None
        self._size_bytes = int(self.vectors.nbytes)

    def _search(self, query: np.ndarray, k: int) -> tuple[list[int], list[float]]:
        assert self.vectors is not None
        scores = self.vectors @ query
        k_eff = min(k, len(scores))
        top = np.argpartition(-scores, k_eff - 1)[:k_eff]
        order = top[np.argsort(-scores[top], kind="stable")]
        return order.tolist(), scores[order].tolist()


class FaissFlatIndex(VectorIndex):
    backend = "faiss-flat"

    def _build(self, vectors: np.ndarray) -> None:
        import faiss

        self._index = faiss.IndexFlatIP(self.dim)
        self._index.add(vectors)
        self._size_bytes = int(vectors.nbytes)

    def _add(self, vectors: np.ndarray, start: int) -> None:
        self._index.add(vectors)
        self._size_bytes += int(vectors.nbytes)

    def _search(self, query: np.ndarray, k: int) -> tuple[list[int], list[float]]:
        size = self.vectors.shape[0] if self.vectors is not None else 0
        scores, ids = self._index.search(query[None, :], min(k, size))
        return ids[0].tolist(), scores[0].tolist()


class FaissHNSWIndex(VectorIndex):
    backend = "faiss-hnsw"

    def __init__(
        self, dim: int, M: int = 32, ef_construction: int = 200, ef_search: int = 64
    ) -> None:
        super().__init__(dim)
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search

    def _build(self, vectors: np.ndarray) -> None:
        import faiss

        index = faiss.IndexHNSWFlat(self.dim, self.M, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = self.ef_construction
        index.hnsw.efSearch = self.ef_search
        index.add(vectors)
        self._index = index
        self._size_bytes = int(vectors.nbytes + vectors.shape[0] * self.M * 2 * 4)

    def _add(self, vectors: np.ndarray, start: int) -> None:
        self._index.add(vectors)
        self._size_bytes += int(vectors.nbytes + vectors.shape[0] * self.M * 2 * 4)

    def _search(self, query: np.ndarray, k: int) -> tuple[list[int], list[float]]:
        scores, ids = self._index.search(query[None, :], k)
        return ids[0].tolist(), scores[0].tolist()

    def set_ef_search(self, ef: int) -> None:
        self.ef_search = ef
        self._index.hnsw.efSearch = ef

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {"M": self.M, "ef_construction": self.ef_construction, "ef_search": self.ef_search}
        )
        return base


class HnswlibIndex(VectorIndex):
    backend = "hnswlib"

    def __init__(
        self, dim: int, M: int = 32, ef_construction: int = 200, ef_search: int = 64
    ) -> None:
        super().__init__(dim)
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search

    def _build(self, vectors: np.ndarray) -> None:
        import hnswlib

        index = hnswlib.Index(space="cosine", dim=self.dim)
        index.init_index(
            max_elements=max(len(vectors), 1), ef_construction=self.ef_construction, M=self.M
        )
        index.add_items(vectors, np.arange(len(vectors)))
        index.set_ef(self.ef_search)
        self._index = index
        self._size_bytes = int(vectors.nbytes + len(vectors) * self.M * 2 * 4)

    def _add(self, vectors: np.ndarray, start: int) -> None:
        needed = start + len(vectors)
        if needed > self._index.get_max_elements():
            self._index.resize_index(max(needed, 2 * self._index.get_max_elements()))
        self._index.add_items(vectors, np.arange(start, needed))
        self._size_bytes += int(vectors.nbytes + len(vectors) * self.M * 2 * 4)

    def _search(self, query: np.ndarray, k: int) -> tuple[list[int], list[float]]:
        size = self.vectors.shape[0] if self.vectors is not None else 0
        labels, distances = self._index.knn_query(query, k=min(k, size))
        return labels[0].tolist(), (1.0 - distances[0]).tolist()

    def set_ef_search(self, ef: int) -> None:
        self.ef_search = ef
        self._index.set_ef(ef)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {"M": self.M, "ef_construction": self.ef_construction, "ef_search": self.ef_search}
        )
        return base


class OwnHNSWIndex(VectorIndex):
    backend = "own-hnsw"

    def __init__(
        self,
        dim: int,
        M: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
        compiler: str = "auto",
        seed: int = 42,
    ) -> None:
        super().__init__(dim)
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.compiler = compiler
        self.seed = seed

    def _build(self, vectors: np.ndarray) -> None:
        from neuralsearch.hnsw import get_hnsw_class

        cls = get_hnsw_class(self.compiler)
        self._graph = cls(
            dim=self.dim,
            M=self.M,
            ef_construction=self.ef_construction,
            ef_search=self.ef_search,
            seed=self.seed,
        )
        self._graph.add_batch(vectors)
        self._size_bytes = int(self._graph.stats()["memory_bytes"])

    def _add(self, vectors: np.ndarray, start: int) -> None:
        self._graph.add_batch(vectors)
        self._size_bytes = int(self._graph.stats()["memory_bytes"])

    def _search(self, query: np.ndarray, k: int) -> tuple[list[int], list[float]]:
        return self._graph.search(query, k=k, ef=self.ef_search)

    def set_ef_search(self, ef: int) -> None:
        self.ef_search = ef
        self._graph.ef_search = ef

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        graph_stats = self._graph.stats() if hasattr(self, "_graph") else {}
        base.update(
            {
                "backend": f"own-hnsw-{getattr(self._graph, 'kind', 'python')}",
                "M": self.M,
                "ef_construction": self.ef_construction,
                "ef_search": self.ef_search,
                "levels": graph_stats.get("levels"),
                "links": graph_stats.get("links"),
            }
        )
        return base


INDEX_REGISTRY: dict[str, type[VectorIndex]] = {
    "flat": FlatIndex,
    "faiss-flat": FaissFlatIndex,
    "faiss-hnsw": FaissHNSWIndex,
    "hnswlib": HnswlibIndex,
    "own-hnsw": OwnHNSWIndex,
}


def make_index(kind: str, dim: int, **kwargs: Any) -> VectorIndex:
    """Create a vector index by registry name."""
    if kind not in INDEX_REGISTRY:
        raise ValueError(f"unknown index kind {kind!r}; choose from {sorted(INDEX_REGISTRY)}")
    return INDEX_REGISTRY[kind](dim=dim, **kwargs)


def available_index_kinds() -> list[str]:
    """Indexes whose third-party dependency is importable right now."""
    kinds = ["flat", "own-hnsw"]
    for kind, module in (("faiss-flat", "faiss"), ("faiss-hnsw", "faiss"), ("hnswlib", "hnswlib")):
        try:
            __import__(module)
            kinds.append(kind)
        except ImportError:
            continue
    return kinds
