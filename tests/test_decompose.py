"""Tests for query decomposition and iterative retrieval."""

from __future__ import annotations

from neuralsearch.rag.answer import Answerer
from neuralsearch.rag.decompose import DecomposeAnswerer, IterativeRetriever

TEXTS = {
    "d1": "Aspirin reduces the risk of heart attack in adults.",
    "d2": "Statins lower cholesterol in most patients.",
    "d3": "Regular exercise improves cardiovascular health over time.",
}


class StubRetriever:
    name = "stub"

    def __init__(self, ranking: list[tuple[str, float]]) -> None:
        self.ranking = ranking
        self.queries: list[str] = []

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        self.queries.append(query)
        return self.ranking[:k]

    def stats(self) -> dict[str, object]:
        return {"backend": "stub"}


def test_decompose_remaps_citations_to_merged_evidence() -> None:
    def retrieve(query: str, k: int = 100) -> list[tuple[str, float]]:
        if "aspirin" in query:
            return [("d1", 2.0)]
        if "statins" in query:
            return [("d2", 1.0)]
        return [("d3", 0.1)]

    class RoutingRetriever(StubRetriever):
        def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
            self.queries.append(query)
            return retrieve(query, k=k)

    base = Answerer(
        {"hybrid": RoutingRetriever([])},
        TEXTS,
        min_coverage=0.5,
    )
    decomposer = DecomposeAnswerer(
        base,
        base.retrievers,
        TEXTS,
        decompose_fn=lambda question: ["aspirin heart attack risk", "statins cholesterol"],
    )
    answer = decomposer.answer("which drug helps?", mode="hybrid")
    assert answer.method == "decompose"
    assert [e.doc_id for e in answer.evidence] == ["d1", "d2"]
    assert [e.marker for e in answer.evidence] == [1, 2]
    # Each hop's local [1] was rewritten: d1 is [1], d2 is [2].
    assert "[1]" in answer.answer and "[2]" in answer.answer
    assert answer.cited == [1, 2]
    assert any("decomposed into 2 sub-questions" in note for note in answer.notes)


def test_decompose_reuses_marker_for_same_document() -> None:
    base = Answerer({"hybrid": StubRetriever([("d1", 1.0)])}, TEXTS, min_coverage=0.1)
    decomposer = DecomposeAnswerer(
        base,
        base.retrievers,
        TEXTS,
        decompose_fn=lambda question: ["aspirin heart attack", "aspirin risk"],
    )
    answer = decomposer.answer("does aspirin help heart attack risk?", mode="hybrid")
    assert len(answer.evidence) == 1
    assert answer.evidence[0].marker == 1
    assert answer.cited == [1]
    assert "[2]" not in answer.answer


def test_decompose_skips_refused_hops_and_handles_all_refusals() -> None:
    class RefusingRetriever(StubRetriever):
        def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
            self.queries.append(query)
            if "aspirin" in query:
                return [("d1", 2.0)]
            return [("d3", 0.1)]

    base = Answerer({"hybrid": RefusingRetriever([])}, TEXTS, min_coverage=0.5)
    decomposer = DecomposeAnswerer(
        base,
        base.retrievers,
        TEXTS,
        decompose_fn=lambda question: ["aspirin heart attack risk", "quantum chromodynamics"],
    )
    answer = decomposer.answer("does aspirin help?", mode="hybrid")
    assert answer.method == "decompose"
    assert answer.cited == [1]
    assert "No supporting evidence" not in answer.answer

    all_refused = DecomposeAnswerer(
        base,
        base.retrievers,
        TEXTS,
        decompose_fn=lambda question: ["quantum chromodynamics", "penguin arctic"],
    )
    empty = all_refused.answer("does aspirin help?", mode="hybrid")
    assert empty.method == "none"
    assert empty.insufficient
    assert empty.cited == []
    assert "No supporting evidence" in empty.answer


def test_decompose_single_subquestion_delegates() -> None:
    retriever = StubRetriever([("d1", 1.0)])
    base = Answerer({"hybrid": retriever}, TEXTS)
    decomposer = DecomposeAnswerer(
        base, base.retrievers, TEXTS, decompose_fn=lambda question: [question]
    )
    answer = decomposer.answer("does aspirin reduce heart attack risk?", mode="hybrid")
    assert answer.method == "extractive"
    assert retriever.queries == ["does aspirin reduce heart attack risk?"]


def test_iterative_rewrites_query_when_coverage_is_low() -> None:
    class TwoRoundRetriever(StubRetriever):
        def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
            self.queries.append(query)
            if query.count("reduces") >= 2:
                return [("d1", 2.0)]
            return [("d2", 1.0)]

    retriever = TwoRoundRetriever([])
    iterative = IterativeRetriever({"hybrid": retriever}, TEXTS, max_rounds=2, min_coverage=0.9)
    answer = iterative.answer("does aspirin reduces heart attack risk", mode="hybrid", k=5)
    assert len(retriever.queries) == 2
    assert retriever.queries[1] != retriever.queries[0]
    assert "reduces" in retriever.queries[1]
    assert answer.coverage == 1.0
    assert answer.method == "iterative"
    assert answer.cited == [1]


def test_iterative_with_answerer_uses_loop_evidence() -> None:
    loop_retriever = StubRetriever([("d1", 2.0)])
    answerer_retriever = StubRetriever([("d3", 1.0)])
    base = Answerer({"hybrid": answerer_retriever}, TEXTS)
    iterative = IterativeRetriever({"hybrid": loop_retriever}, TEXTS, answerer=base, max_rounds=1)
    answer = iterative.answer("does aspirin reduce heart attack risk", mode="hybrid", k=5)
    assert answerer_retriever.queries == []  # the answerer read the loop evidence
    assert [e.doc_id for e in answer.evidence] == ["d1"]
    assert answer.cited == [1]
    assert any(note.startswith("round 1:") for note in answer.notes)


def test_iterative_fallback_refuses_low_coverage() -> None:
    retriever = StubRetriever([("d3", 0.5)])
    iterative = IterativeRetriever({"hybrid": retriever}, TEXTS, max_rounds=2, min_coverage=0.8)
    answer = iterative.answer("does aspirin reduce heart attack risk", mode="hybrid")
    assert answer.method == "none"
    assert answer.insufficient
    assert "No supporting evidence" in answer.answer
    # Missing terms were searched in round 2.
    assert len(retriever.queries) == 2
