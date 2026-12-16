"""A small thread-safe LRU cache with an optional time limit per entry.

Used for query embeddings (no time limit: a query always encodes the same way)
and for search results (a time limit, and cleared when documents change). It
lives in one process; each API worker keeps its own.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

V = TypeVar("V")


class TTLCache(Generic[V]):
    """At most ``maxsize`` entries, each kept for ``ttl_s`` seconds (``None``: forever).

    ``maxsize=0`` turns the cache off: every lookup misses and nothing is kept.
    ``clear`` bumps :attr:`generation`, so a value computed before a clear can
    be refused with ``put(..., generation=g)`` instead of resurrecting stale data.
    """

    def __init__(
        self,
        maxsize: int,
        ttl_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if maxsize < 0:
            raise ValueError("maxsize must be 0 or more")
        if ttl_s is not None and ttl_s <= 0:
            raise ValueError("ttl_s must be positive (or None for no limit)")
        self.maxsize = maxsize
        self.ttl_s = ttl_s
        self._clock = clock
        self._data: OrderedDict[Hashable, tuple[float, V]] = OrderedDict()
        self._lock = threading.Lock()
        self.generation = 0
        self.hits = 0
        self.misses = 0

    def get(self, key: Hashable) -> V | None:
        with self._lock:
            entry = self._data.get(key)
            if entry is not None:
                stored_at, value = entry
                if self.ttl_s is None or self._clock() - stored_at < self.ttl_s:
                    self._data.move_to_end(key)
                    self.hits += 1
                    return value
                del self._data[key]
            self.misses += 1
            return None

    def put(self, key: Hashable, value: V, generation: int | None = None) -> bool:
        """Store ``value``; refused (``False``) when off or after a newer clear."""
        with self._lock:
            if self.maxsize == 0 or (generation is not None and generation != self.generation):
                return False
            self._data[key] = (self._clock(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)
            return True

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self.generation += 1

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)
