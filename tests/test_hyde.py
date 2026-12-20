"""Tests for the HyDE retriever wrapper and HyDE answerer."""

from __future__ import annotations

import numpy as np

from neuralsearch.dense.hyde import HyDEAnswerer, HyDERetriever
from neuralsearch.rag.answer import Answerer


class _StubDense:
    name = "dense"

    def __init__(self, ranking: list[tuple[str, float]]) -> None:
        self.ranking = ranking
        self.queries: list[str] = []
        self.vectors: list[np.ndarray] = []

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        self.queries.append(query)
        return self.ranking[:k]

    def search_vector(self, vector: np.ndarray, k: int = 100) -> list[tuple[str, float]]:
        self.vectors.append(vector)
        return self.ranking[:k]

    def stats(self) -> dict[str, object]:
        return {"backend": "dense"}


TEXTS = {
    "d1": "Aspirin reduces the risk of heart attack in adults.",
    "d2": "Statins lower cholesterol.",
}


def test_hyde_searches_with_hypothetical_answer() -> None:
    base = _StubDense([("d1", 1.0)])
    seen: list[str] = []

    def generate(prompt: str) -> str:
        seen.append(prompt)
        return "Aspirin thins the blood and lowers heart attack risk."

    hyde = HyDERetriever(base, generate)
    hits = hyde.search("which drug prevents heart attacks?", k=5)
    assert hits == [("d1", 1.0)]
    assert base.queries == ["Aspirin thins the blood and lowers heart attack risk."]
    assert "which drug prevents heart attacks?" in seen[0]


def test_hyde_falls_back_to_question_on_empty_or_error() -> None:
    base = _StubDense([("d1", 1.0)])
    assert HyDERetriever(base, lambda prompt: None).search("q") == [("d1", 1.0)]
    assert base.queries[-1] == "q"

    def explode(prompt: str) -> str:
        raise RuntimeError("offline")

    assert HyDERetriever(base, explode).search("q2") == [("d1", 1.0)]
    assert base.queries[-1] == "q2"


def test_hyde_without_generator_uses_question() -> None:
    base = _StubDense([("d1", 1.0)])
    hyde = HyDERetriever(base)
    assert hyde.search("plain question") == [("d1", 1.0)]
    assert base.queries == ["plain question"]
    stats = hyde.stats()
    assert stats["backend"] == "hyde+dense"
    assert stats["hyde"] is False


def test_hyde_search_vector_passes_vector_through() -> None:
    base = _StubDense([("d1", 1.0)])
    hyde = HyDERetriever(base, lambda prompt: "ignored")
    vector = np.zeros(4, dtype=np.float32)
    assert hyde.search_vector(vector, k=3) == [("d1", 1.0)]
    assert base.vectors == [vector]
    assert base.queries == []


def test_hyde_answerer_does_not_mutate_shared_retrievers() -> None:
    class Stub:
        name = "hybrid"

        def __init__(self, ranking: list[tuple[str, float]]) -> None:
            self.ranking = ranking
            self.queries: list[str] = []

        def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
            self.queries.append(query)
            return self.ranking[:k]

        def stats(self) -> dict[str, object]:
            return {"backend": "hybrid"}

    original = Stub([("d2", 1.0)])
    base = _StubDense([("d1", 1.0)])
    hyde = HyDERetriever(base, lambda prompt: "Aspirin reduces heart attack risk.")
    answerer = Answerer({"hybrid": original, "other": Stub([("d2", 1.0)])}, TEXTS)
    wrapped = HyDEAnswerer(answerer, hyde)
    result = wrapped.answer("does aspirin reduce heart attack risk", mode="hybrid")
    assert result.evidence[0].doc_id == "d1"
    assert original.queries == []
    assert answerer.retrievers["hybrid"] is original
    assert wrapped.stats()["backend"] == "hyde-answer+hyde"
