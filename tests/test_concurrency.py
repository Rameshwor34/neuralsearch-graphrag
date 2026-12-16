"""Result cache, query batching and parallel hybrid search."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from neuralsearch.api.service import SearchService
from neuralsearch.api.store import LiveIndex, NewDocument
from neuralsearch.cache import TTLCache
from neuralsearch.dense.batching import QueryBatcher
from neuralsearch.hybrid.retriever import HybridRetriever
from neuralsearch.lexical.retriever import BM25Retriever


# -------------------------------------------------------------------- cache
class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_cache_expires_evicts_and_counts():
    clock = Clock()
    cache: TTLCache[int] = TTLCache(maxsize=2, ttl_s=10, clock=clock)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # "a" is now the most recent
    cache.put("c", 3)
    assert cache.get("b") is None  # least recent went first
    clock.now = 11
    assert cache.get("a") is None and cache.get("c") is None
    assert (cache.hits, cache.misses) == (1, 3)


def test_a_value_computed_before_a_clear_is_refused():
    cache: TTLCache[int] = TTLCache(maxsize=4)
    generation = cache.generation
    cache.clear()
    assert cache.put("q", 1, generation=generation) is False
    assert cache.get("q") is None
    assert cache.put("q", 1, generation=cache.generation) is True


def test_size_zero_turns_the_cache_off():
    cache: TTLCache[int] = TTLCache(maxsize=0)
    assert cache.put("q", 1) is False and cache.get("q") is None
    with pytest.raises(ValueError):
        TTLCache(maxsize=1, ttl_s=0)


# ------------------------------------------------------------------ batcher
class SlowEncoder:
    name = "slow"

    def __init__(self, delay: float = 0.05) -> None:
        self.delay = delay
        self.batches: list[list[str]] = []
        self.fail_on: str | None = None

    def encode_queries(self, queries, batch_size=None):
        self.batches.append(list(queries))
        time.sleep(self.delay)
        if self.fail_on in queries:
            raise RuntimeError("model fell over")
        return np.array([[float(len(q)), 1.0] for q in queries], dtype=np.float32)


def run_threads(batcher, queries):
    out: dict[str, object] = {}

    def one(query):
        try:
            out[query] = batcher.encode_query(query)
        except Exception as exc:
            out[query] = exc

    threads = [threading.Thread(target=one, args=(q,)) for q in queries]
    for thread in threads:
        thread.start()
        time.sleep(0.002)
    for thread in threads:
        thread.join(5)
    return out


def test_a_lone_query_is_encoded_at_once():
    encoder = SlowEncoder(delay=0.0)
    batcher = QueryBatcher(encoder)
    vector = batcher.encode_query("kettle")
    assert vector.tolist() == [6.0, 1.0]
    assert encoder.batches == [["kettle"]]
    assert batcher.name == "slow"  # other attributes come from the encoder


def test_queries_that_arrive_together_share_a_batch():
    encoder = SlowEncoder()
    batcher = QueryBatcher(encoder, max_batch=8)
    queries = [f"q{i:02d}" for i in range(10)]
    out = run_threads(batcher, queries)
    for query in queries:
        assert out[query].tolist() == [float(len(query)), 1.0]
    assert sum(len(b) for b in encoder.batches) == 10
    assert len(encoder.batches) < 10
    assert max(len(b) for b in encoder.batches) <= 8
    assert batcher.stats()["queries"] == 10


def test_an_encoder_error_reaches_every_waiting_query_and_the_batcher_recovers():
    encoder = SlowEncoder()
    encoder.fail_on = "bad"
    batcher = QueryBatcher(encoder)
    out = run_threads(batcher, ["first", "bad", "third"])
    assert any(isinstance(v, RuntimeError) for v in out.values())
    encoder.fail_on = None
    assert batcher.encode_query("after").tolist() == [5.0, 1.0]


# ------------------------------------------------------------ hybrid parallel
class SleepyRetriever:
    def __init__(self, name, hits, delay=0.1):
        self.name = name
        self.hits = hits
        self.delay = delay
        self.threads: list[str] = []

    def search(self, query, k=100):
        self.threads.append(threading.current_thread().name)
        time.sleep(self.delay)
        return self.hits[:k]

    def stats(self):
        return {"backend": self.name}


def test_parallel_hybrid_searches_parts_at_once_with_the_same_ranking():
    a = SleepyRetriever("a", [("d1", 3.0), ("d2", 2.0)])
    b = SleepyRetriever("b", [("d2", 9.0), ("d3", 1.0)])
    serial = HybridRetriever([a, b]).search("q", k=3)
    started = time.perf_counter()
    parallel = HybridRetriever([a, b], parallel=True).search("q", k=3)
    took = time.perf_counter() - started
    assert parallel == serial
    assert took < 0.19  # two 0.1 s parts, run side by side
    assert b.threads[-1].startswith("hybrid-part")


# ---------------------------------------------------------------- service
def counting_service():
    texts = {"d1": "kettle warranty two years", "d2": "toaster warranty five years"}
    ids = list(texts)
    bm25 = BM25Retriever(ids, [texts[i] for i in ids])
    calls = {"n": 0}
    real = bm25.search

    def counted(query, k=100):
        calls["n"] += 1
        return real(query, k=k)

    bm25.search = counted  # type: ignore[method-assign]
    live = LiveIndex(texts=texts, corpus_ids=ids, bm25=bm25)
    service = SearchService(
        ids, texts, {"bm25": bm25}, live=live, result_cache=TTLCache(maxsize=16, ttl_s=60)
    )
    return service, calls


def test_repeated_searches_come_from_the_cache_until_documents_change():
    service, calls = counting_service()
    first = service.search("warranty", mode="bm25", k=2)
    again = service.search("warranty", mode="bm25", k=2)
    assert calls["n"] == 1
    assert (first["cached"], again["cached"]) == (False, True)
    assert again["results"] == first["results"]
    # A page or a filter reuses the same cached ranking only when the depth matches.
    service.search("warranty", mode="bm25", k=2, highlights=False)
    assert calls["n"] == 1

    service.add_documents([NewDocument(id="d3", text="kettle descaling guide warranty")])
    fresh = service.search("warranty", mode="bm25", k=2)
    assert fresh["cached"] is False and calls["n"] == 2
    assert "neuralsearch_result_cache_hits_total 2" in service.prometheus()
