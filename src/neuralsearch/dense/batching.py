"""Encode concurrent queries together, without making a lone query wait.

Each request thread calls :meth:`QueryBatcher.encode_query`. If no encode is
running, the caller encodes at once (a batch of one: no added latency). Queries
that arrive while an encode runs queue up, and when it finishes the same thread
encodes everything that queued in one batch, up to ``max_batch``. Under load the
model sees a few large batches instead of many single queries, which is far
cheaper per query on a GPU and still cheaper on a CPU.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

import numpy as np


class _Slot:
    __slots__ = ("done", "error", "text", "value")

    def __init__(self, text: str) -> None:
        self.text = text
        self.done = threading.Event()
        self.value: np.ndarray | None = None
        self.error: BaseException | None = None


class QueryBatcher:
    """Wraps an encoder; batches ``encode_query`` calls from many threads."""

    def __init__(self, encoder: Any, max_batch: int = 32) -> None:
        if max_batch < 1:
            raise ValueError("max_batch must be at least 1")
        self.inner = encoder
        self.max_batch = max_batch
        self._lock = threading.Lock()
        self._pending: list[_Slot] = []
        self._running = False
        self.batches = 0
        self.queries = 0
        self.largest_batch = 0

    def __getattr__(self, name: str) -> Any:
        # name, device, fp16, spec, encode_passages... come from the encoder.
        return getattr(self.inner, name)

    def encode_queries(self, queries: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        return np.asarray(self.inner.encode_queries(list(queries), batch_size=batch_size))

    def encode_query(self, query: str) -> np.ndarray:
        slot = _Slot(query)
        with self._lock:
            self._pending.append(slot)
            lead = not self._running
            if lead:
                self._running = True
        if lead:
            self._drain()
        slot.done.wait()
        if slot.error is not None:
            raise slot.error
        assert slot.value is not None
        return slot.value

    def _drain(self) -> None:
        """Encode queued queries batch by batch until none are left."""
        while True:
            with self._lock:
                batch = self._pending[: self.max_batch]
                del self._pending[: self.max_batch]
                if not batch:
                    self._running = False
                    return
            try:
                vectors = np.asarray(self.inner.encode_queries([s.text for s in batch]))
                if len(vectors) != len(batch):
                    raise RuntimeError(f"encoder returned {len(vectors)} vectors for {len(batch)}")
            except BaseException as exc:  # every waiter must wake, even on errors
                for slot in batch:
                    slot.error = exc
                    slot.done.set()
                if not isinstance(exc, Exception):
                    with self._lock:
                        rest, self._pending = self._pending, []
                        self._running = False
                    for slot in rest:
                        slot.error = exc
                        slot.done.set()
                    raise
                continue
            with self._lock:
                self.batches += 1
                self.queries += len(batch)
                self.largest_batch = max(self.largest_batch, len(batch))
            for slot, vector in zip(batch, vectors, strict=True):
                slot.value = vector
                slot.done.set()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "batches": self.batches,
                "queries": self.queries,
                "largest_batch": self.largest_batch,
            }
