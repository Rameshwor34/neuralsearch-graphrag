"""build_service wiring, with a stand-in runner so no model is downloaded."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from neuralsearch.api import bootstrap
from neuralsearch.api.store import NewDocument
from neuralsearch.dense.retriever import DenseRetriever
from neuralsearch.hybrid.retriever import HybridRetriever
from neuralsearch.lexical.retriever import BM25Retriever

DIM = 64
TEXTS = {
    "d1": "Aspirin reduces the risk of heart attack in older patients.",
    "d2": "Statins lower cholesterol levels in patients with heart disease.",
    "d3": "Metformin treats type 2 diabetes and improves insulin sensitivity.",
}


class HashEncoder:
    name = "hash-64"
    device = "cpu"
    fp16 = False
    spec = SimpleNamespace(hf_name="test/hash-64")

    def _one(self, text: str) -> np.ndarray:
        vector = np.zeros(DIM, dtype=np.float32)
        for word in text.lower().split():
            word = word.strip(".,")
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        return vector

    def encode_passages(self, texts):
        return np.stack([self._one(t) for t in texts])

    def encode_query(self, text):
        return self._one(text)


class FakeRunner:
    """The slice of BenchmarkRunner that build_service uses."""

    fail: ClassVar[dict[str, Exception]] = {}

    def __init__(self, corpus, model, device, **options) -> None:
        self.options = options
        self.name = "fake"
        self.doc_ids = list(TEXTS)
        self.text_by_id = dict(TEXTS)
        self._encoder = HashEncoder()
        self._bm25: BM25Retriever | None = None

    def _maybe_fail(self, mode: str) -> None:
        if mode in self.fail:
            raise self.fail[mode]

    def encoder(self) -> HashEncoder:
        self._maybe_fail("encoder")
        return self._encoder

    def bm25(self) -> BM25Retriever:
        self._maybe_fail("bm25")
        if self._bm25 is None:
            self._bm25 = BM25Retriever(self.doc_ids, [TEXTS[i] for i in self.doc_ids])
        return self._bm25

    def dense(self, kind: str = "flat", **kwargs) -> DenseRetriever:
        self._maybe_fail("dense")
        vectors = self.encoder().encode_passages([TEXTS[i] for i in self.doc_ids])
        return DenseRetriever(self.encoder(), self.doc_ids, vectors, kind, **kwargs)

    def hybrid(
        self, parts=None, parallel=False, fusion="rrf", weights=None, label="hybrid-rrf"
    ) -> HybridRetriever:
        # Like the real runner: without parts it builds its own flat dense index.
        return HybridRetriever(
            list(parts) if parts else [self.bm25(), self.dense("flat")],
            parallel=parallel,
            fusion=fusion,
            weights=weights,
            label=label,
        )

    def rerank(self, base, depth=50):
        self._maybe_fail("rerank")
        return base

    def graph(self, base, hops=2):
        self._maybe_fail("graph")
        return SimpleNamespace(graph_obj=None, search=base.search, name="graph")


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setattr("neuralsearch.bench.pipeline.BenchmarkRunner", FakeRunner)
    monkeypatch.setenv("NEURALSEARCH_STORE", "off")
    monkeypatch.setenv("NEURALSEARCH_DENSE_INDEX", "flat")
    FakeRunner.fail = {}
    return FakeRunner


def test_hybrid_fuses_the_served_dense_index(runner):
    service = bootstrap.build_service(dataset="fake", include_graph=False, include_rerank=False)
    dense = service.retrievers["dense"]
    hybrid = service.retrievers["hybrid"]
    inner = hybrid.__dict__.get("_inner", hybrid)
    served_dense = dense.__dict__.get("_inner", dense)
    assert any(part is served_dense for part in inner.retrievers)


def _inner_hybrid(service):
    hybrid = service.retrievers["hybrid"]
    return hybrid.__dict__.get("_inner", hybrid)


def test_hybrid_uses_weighted_fusion_by_default(runner):
    service = bootstrap.build_service(dataset="fake", include_graph=False, include_rerank=False)
    inner = _inner_hybrid(service)
    assert inner.fusion == "weighted"
    assert inner.weights == pytest.approx([0.3, 0.7])


def test_hybrid_fusion_settings_reach_the_retriever(runner, monkeypatch):
    monkeypatch.setenv("NEURALSEARCH_HYBRID_FUSION", "rrf")
    monkeypatch.setenv("NEURALSEARCH_HYBRID_DENSE_WEIGHT", "0.5")
    service = bootstrap.build_service(dataset="fake", include_graph=False, include_rerank=False)
    inner = _inner_hybrid(service)
    assert inner.fusion == "rrf"
    assert inner.weights == pytest.approx([0.5, 0.5])
    assert service.retrievers["hybrid"].search("toaster warranty", k=3)


def test_documents_added_at_run_time_reach_hybrid_through_dense(runner):
    service = bootstrap.build_service(dataset="fake", include_graph=False, include_rerank=False)
    service.add_documents([NewDocument(id="t1", text="Toaster warranty lasts two years.")])
    hybrid = service.retrievers["hybrid"]
    inner = hybrid.__dict__.get("_inner", hybrid)
    dense_part = next(p for p in inner.retrievers if isinstance(p, DenseRetriever))
    assert "t1#0" in dense_part.corpus_ids or "t1" in dense_part.corpus_ids


def test_rerank_model_setting_reaches_the_runner(runner, monkeypatch):
    built = []
    monkeypatch.setattr(
        "neuralsearch.bench.pipeline.BenchmarkRunner",
        lambda *a, **kw: built.append(FakeRunner(*a, **kw)) or built[-1],
    )
    bootstrap.build_service(dataset="fake", include_graph=False, include_rerank=False)
    assert built[-1].options["rerank_model"] == "cross-encoder/ms-marco-MiniLM-L-6-v2"

    monkeypatch.setenv("NEURALSEARCH_RERANK_MODEL", "BAAI/bge-reranker-base")
    bootstrap.build_service(dataset="fake", include_graph=False, include_rerank=False)
    assert built[-1].options["rerank_model"] == "BAAI/bge-reranker-base"
    assert built[-1].options["rerank_int8"] is False

    monkeypatch.setenv("NEURALSEARCH_RERANK_INT8", "on")
    bootstrap.build_service(dataset="fake", include_graph=False, include_rerank=False)
    assert built[-1].options["rerank_int8"] is True
