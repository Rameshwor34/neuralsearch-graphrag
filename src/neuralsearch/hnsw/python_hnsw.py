"""Hierarchical Navigable Small World graphs, pure Python.

Implements the algorithm from Malkov & Yashunin (arXiv:1603.09320):

1. every node draws a maximum level from ``floor(-ln(U) * mL)`` with
   ``mL = 1 / ln(M)``, so levels shrink geometrically;
2. an insert descends greedily from the top layer (``ef=1``) to the node's own
   layer, then searches each lower layer with ``efConstruction`` candidates and
   links the best ``M`` neighbours chosen by the heuristic;
3. search descends the upper layers greedily and finishes layer 0 with
   ``efSearch`` candidates.

Distances are cosine: vectors are L2-normalised on insert, so
``distance = 1 - dot``. No external dependency beyond numpy, which makes this a
trustworthy reference for the C++ core.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence

import numpy as np


class HNSW:
    """A single HNSW index over float32 vectors."""

    kind = "python"

    def __init__(
        self,
        dim: int,
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
        seed: int = 42,
        metric: str = "cosine",
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if M < 2:
            raise ValueError("M must be at least 2")
        self.dim = int(dim)
        self.M = int(M)
        self.M0 = 2 * int(M)  # layer 0 keeps twice the links
        self.ef_construction = max(int(ef_construction), self.M)
        self.ef_search = max(int(ef_search), 1)
        self.mL = 1.0 / math.log(self.M)
        self.metric = metric
        self._rng = np.random.default_rng(seed)

        self.vectors: list[np.ndarray] = []
        self.node_level: list[int] = []
        self.graphs: list[dict[int, list[int]]] = [{}]
        self.entry_point: int | None = None
        self.max_level: int = -1
        self._matrix: np.ndarray | None = None
        self._matrix_size = 0

    # ----------------------------------------------------------------- basics
    def __len__(self) -> int:
        return len(self.vectors)

    @property
    def size(self) -> int:
        return len(self.vectors)

    def _normalise(self, vector: np.ndarray) -> np.ndarray:
        vec = np.asarray(vector, dtype=np.float32)
        if vec.shape[-1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vec.shape[-1]}")
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def _distance(self, query: np.ndarray, node: int) -> float:
        """Cosine distance in [0, 2]; smaller is closer."""
        return 1.0 - float(np.dot(query, self.vectors[node]))

    def _random_level(self) -> int:
        return int(-math.log(max(self._rng.random(), 1e-12)) * self.mL)

    # ------------------------------------------------------------ graph search
    def _search_layer(
        self,
        query: np.ndarray,
        entry_points: Sequence[int],
        ef: int,
        level: int,
    ) -> list[tuple[float, int]]:
        """Best-first search inside one layer; returns ``(distance, node)`` asc."""
        graph = self.graphs[level]
        visited: set[int] = set(entry_points)
        candidates: list[tuple[float, int]] = []
        results: list[tuple[float, int]] = []  # max-heap via negation

        for ep in entry_points:
            dist = self._distance(query, ep)
            heapq.heappush(candidates, (dist, ep))
            heapq.heappush(results, (-dist, ep))

        while candidates:
            dist, node = heapq.heappop(candidates)
            worst = -results[0][0]
            if dist > worst and len(results) >= ef:
                break
            for neighbour in graph.get(node, ()):
                if neighbour in visited:
                    continue
                visited.add(neighbour)
                ndist = self._distance(query, neighbour)
                worst = -results[0][0]
                if len(results) < ef or ndist < worst:
                    heapq.heappush(candidates, (ndist, neighbour))
                    heapq.heappush(results, (-ndist, neighbour))
                    if len(results) > ef:
                        heapq.heappop(results)
        return sorted((-neg, node) for neg, node in results)

    def _select_neighbours(
        self, query: np.ndarray, candidates: list[tuple[float, int]], M: int
    ) -> list[int]:
        """Heuristic neighbour selection (algorithm 4): keep diverse directions.

        A candidate is kept only when it is closer to the query than to every
        neighbour already selected. Drops redundant links inside dense clusters
        and keeps the graph navigable.
        """
        selected: list[int] = []
        selected_vecs: list[np.ndarray] = []
        for dist, node in candidates:
            if len(selected) >= M:
                break
            vec = self.vectors[node]
            if all(1.0 - float(np.dot(vec, chosen)) > dist for chosen in selected_vecs):
                selected.append(node)
                selected_vecs.append(vec)
        # Extend with the closest rejected candidates if the heuristic was strict.
        if len(selected) < M:
            for _, node in candidates:
                if len(selected) >= M:
                    break
                if node not in selected:
                    selected.append(node)
        return selected

    # --------------------------------------------------------------- insertion
    def add(self, vector: np.ndarray) -> int:
        """Insert one vector and return its node id."""
        return self.add_batch(np.asarray(vector, dtype=np.float32)[None, :])[0]

    def add_batch(self, vectors: np.ndarray) -> list[int]:
        """Insert a batch of vectors (row-wise)."""
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix[None, :]
        ids: list[int] = []
        for row in matrix:
            ids.append(self._insert(self._normalise(row)))
        self._matrix = None
        return ids

    def _insert(self, vector: np.ndarray) -> int:
        node = len(self.vectors)
        self.vectors.append(vector)
        level = self._random_level()
        self.node_level.append(level)
        while len(self.graphs) <= level:
            self.graphs.append({})
        for lc in range(level + 1):
            self.graphs[lc][node] = []

        if self.entry_point is None:
            self.entry_point = node
            self.max_level = level
            return node

        entry = self.entry_point
        # Greedy descent through the layers above the new node's own level.
        for lc in range(self.max_level, level, -1):
            nearest = self._search_layer(vector, [entry], 1, lc)
            if nearest:
                entry = nearest[0][1]

        for lc in range(min(level, self.max_level), -1, -1):
            candidates = self._search_layer(vector, [entry], self.ef_construction, lc)
            neighbours = self._select_neighbours(vector, candidates, self.M)
            self.graphs[lc][node] = list(neighbours)
            cap = self.M0 if lc == 0 else self.M
            for neighbour in neighbours:
                links = self.graphs[lc][neighbour]
                links.append(node)
                if len(links) > cap:
                    base = self.vectors[neighbour]
                    scored = [
                        (1.0 - float(np.dot(base, self.vectors[other])), other) for other in links
                    ]
                    scored.sort()
                    self.graphs[lc][neighbour] = self._select_neighbours(base, scored, cap)
            if candidates:
                entry = candidates[0][1]

        if level > self.max_level:
            self.max_level = level
            self.entry_point = node
        return node

    # ------------------------------------------------------------------ search
    def search(
        self, query: np.ndarray, k: int = 10, ef: int | None = None
    ) -> tuple[list[int], list[float]]:
        """Return ``(node_ids, scores)`` with cosine similarity, best first."""
        if self.entry_point is None or k <= 0:
            return [], []
        query_vec = self._normalise(query)
        ef_eff = max(int(ef if ef is not None else self.ef_search), k)

        entry = self.entry_point
        for level in range(self.max_level, 0, -1):
            nearest = self._search_layer(query_vec, [entry], 1, level)
            if nearest:
                entry = nearest[0][1]

        results = self._search_layer(query_vec, [entry], ef_eff, 0)[:k]
        ids = [node for _, node in results]
        scores = [1.0 - dist for dist, _ in results]
        return ids, scores

    def search_batch(
        self, queries: np.ndarray, k: int = 10, ef: int | None = None
    ) -> list[list[int]]:
        matrix = np.atleast_2d(np.asarray(queries, dtype=np.float32))
        return [self.search(row, k=k, ef=ef)[0] for row in matrix]

    # ---------------------------------------------------------------- helpers
    @property
    def matrix(self) -> np.ndarray:
        """All vectors as a matrix (rebuilt lazily after inserts)."""
        if self._matrix is None or self._matrix_size != len(self.vectors):
            self._matrix = (
                np.vstack(self.vectors) if self.vectors else np.zeros((0, self.dim), np.float32)
            )
            self._matrix_size = len(self.vectors)
        return self._matrix

    def brute_force(self, query: np.ndarray, k: int = 10) -> list[int]:
        """Exact cosine search, used by the recall tests."""
        if not self.vectors:
            return []
        scores = self.matrix @ self._normalise(query)
        k = min(k, len(scores))
        return np.argsort(-scores, kind="stable")[:k].tolist()

    def stats(self) -> dict[str, float | int | str]:
        links = sum(len(v) for layer in self.graphs for v in layer.values())
        return {
            "backend": f"own-hnsw-{self.kind}",
            "vectors": len(self.vectors),
            "dim": self.dim,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "levels": len(self.graphs),
            "max_level": self.max_level,
            "links": links,
            "memory_bytes": int(self.matrix.nbytes + links * 8 + len(self.vectors) * 8),
        }

    def level_histogram(self) -> dict[int, int]:
        """How many nodes live on each level (check against the geometric law)."""
        histogram: dict[int, int] = {}
        for level in self.node_level:
            histogram[level] = histogram.get(level, 0) + 1
        return dict(sorted(histogram.items()))
