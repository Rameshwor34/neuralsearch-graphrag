"""Cross-encoder reranking with a stand-in model, so no torch or download is needed."""

from __future__ import annotations

import sys
import types

import pytest

from neuralsearch.models import PINNED_REVISIONS
from neuralsearch.rerank import CrossEncoderReranker, RerankRetriever

TEXTS = {
    "a": "bananas are yellow",
    "b": "aspirin reduces the risk of heart attack",
    "c": "heart attack symptoms include chest pain",
}


class OverlapModel:
    """Scores a pair by shared words, like a very small cross-encoder."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def predict(self, pairs, batch_size, show_progress_bar):
        self.calls.append({"pairs": list(pairs), "batch_size": batch_size})
        return [float(len(set(q.split()) & set(p.split()))) for q, p in pairs]


class Base:
    name = "hybrid"

    def __init__(self, ranking):
        self.ranking = ranking
        self.asked: list[int] = []

    def search(self, query, k=100):
        self.asked.append(k)
        return self.ranking[:k]

    def stats(self):
        return {"backend": "hybrid", "parts": 2}


def reranker(model=None, **kwargs) -> CrossEncoderReranker:
    rr = CrossEncoderReranker(device="cpu", **kwargs)
    rr._model = model or OverlapModel()
    return rr


def test_rerank_reorders_the_first_stage():
    base = Base([("a", 3.0), ("c", 2.0), ("b", 1.0)])
    retriever = RerankRetriever(base, reranker(), TEXTS, depth=3)
    hits = retriever.search("aspirin heart attack risk", k=2)
    assert [doc for doc, _ in hits] == ["b", "c"]
    assert base.asked == [3]


def test_blend_keeps_part_of_the_first_stage_score():
    base = Base([("a", 10.0), ("b", 0.0)])
    pure = RerankRetriever(base, reranker(), TEXTS, depth=2).search("aspirin heart", k=2)
    blended = RerankRetriever(base, reranker(), TEXTS, depth=2, blend=1.0).search(
        "aspirin heart", k=2
    )
    assert pure[0][0] == "b" and blended[0][0] == "a"


def test_empty_first_stage_and_empty_passages():
    assert RerankRetriever(Base([]), reranker(), TEXTS).search("x") == []
    assert reranker().score("x", []) == []


def test_scores_come_back_as_floats_in_batches():
    model = OverlapModel()
    rr = reranker(model, batch_size=7)
    assert rr.score("heart attack", [TEXTS["b"], TEXTS["a"]]) == [2.0, 0.0]
    assert model.calls[0]["batch_size"] == 7


def test_stats_label_and_device():
    rr = reranker(fp16=None)
    retriever = RerankRetriever(Base([]), rr, TEXTS, depth=20, label="rerank")
    stats = retriever.stats()
    assert retriever.name == "rerank"
    assert stats["backend"] == "hybrid+rerank" and stats["depth"] == 20 and stats["parts"] == 2
    assert stats["reranker"] == "ms-marco-MiniLM-L-6-v2"
    assert stats["device"] == "cpu" and stats["fp16"] is False


def test_model_loads_lazily_at_the_pinned_revision(monkeypatch):
    made: dict = {}

    class FakeCrossEncoder:
        def __init__(self, name, device, max_length, revision):
            made.update(name=name, device=device, max_length=max_length, revision=revision)

    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    from neuralsearch.rerank import cross_encoder

    monkeypatch.setattr(cross_encoder, "_MODELS", {})
    rr = CrossEncoderReranker(device="cpu", max_length=256)
    assert made == {}
    assert isinstance(rr.model, FakeCrossEncoder)
    assert made["revision"] == PINNED_REVISIONS[rr.model_name] and made["max_length"] == 256

    # A second reranker with the same settings reuses the loaded model.
    made.clear()
    again = CrossEncoderReranker(device="cpu", max_length=256)
    assert again.model is rr.model and made == {}
    other = CrossEncoderReranker(device="cpu", max_length=128)
    assert other.model is not rr.model and made["max_length"] == 128


@pytest.mark.parametrize("has_torch", [False, True])
def test_auto_device_falls_back_to_cpu(monkeypatch, has_torch):
    if has_torch:
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch", torch)
    else:
        monkeypatch.setitem(sys.modules, "torch", None)
    assert CrossEncoderReranker(device="auto").device == "cpu"


def test_length_sorting_scores_short_pairs_first_and_restores_order():
    model = OverlapModel()
    rr = reranker(model)
    passages = [TEXTS["b"], TEXTS["a"], TEXTS["c"]]
    assert rr.score("heart attack", passages) == [2.0, 0.0, 2.0]
    sent = [p for _, p in model.calls[0]["pairs"]]
    assert sent == sorted(passages, key=len)
    unsorted = OverlapModel()
    reranker(unsorted, sort_by_length=False).score("heart", passages)
    assert [p for _, p in unsorted.calls[0]["pairs"]] == passages


def test_quantize_wraps_the_linear_layers_on_cpu_only(monkeypatch):
    calls: list = []

    class Inner:
        def __init__(self) -> None:
            self.dtype = "fp32"

    def quantize_dynamic(inner, layers, dtype, inplace=False):
        calls.append((layers, dtype, inplace))
        inner.dtype = "int8"
        return inner

    torch = types.ModuleType("torch")
    torch.nn = types.SimpleNamespace(Linear="Linear")  # type: ignore[attr-defined]
    torch.qint8 = "qint8"  # type: ignore[attr-defined]
    torch.quantization = types.SimpleNamespace(quantize_dynamic=quantize_dynamic)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)

    class FakeCrossEncoder:
        # Like sentence-transformers 5: ``model`` reads through to the inner
        # network and must not be replaced.
        def __init__(self, name, device, max_length, revision):
            self._inner = Inner()

        @property
        def model(self):
            return self._inner

        @model.setter
        def model(self, value):
            raise AssertionError("the inner model must be quantised in place")

    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    from neuralsearch.rerank import cross_encoder

    monkeypatch.setattr(cross_encoder, "_MODELS", {})
    rr = CrossEncoderReranker(device="cpu", quantize=True)
    assert rr.model.model.dtype == "int8" and calls == [({"Linear"}, "qint8", True)]
    assert rr.stats()["quantized"] is True
    plain = CrossEncoderReranker(device="cpu")
    assert plain.model.model.dtype == "fp32"  # cached apart from the int8 model
    gpu = CrossEncoderReranker(device="cuda", quantize=True)
    assert gpu.model.model.dtype == "fp32" and len(calls) == 1
