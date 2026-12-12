"""Answer-layer tests: citations, grounding, dedupe and the /answer endpoint."""

from __future__ import annotations

import pytest

from neuralsearch.rag.answer import (
    Answerer,
    build_evidence,
    content_terms,
    evidence_coverage,
    extractive_answer,
)

TEXTS = {
    "d1": "Aspirin reduces the risk of heart attack in adults. It works by thinning the blood.",
    "d2": "Aspirin reduces the risk of heart attack in adults. It works by thinning the blood.",
    "d3": "Statins lower cholesterol and reduce cardiovascular events in high-risk patients.",
    "d4": "Regular exercise improves cardiovascular health over the long term.",
}


class StubRetriever:
    def __init__(self, name: str, ranking):
        self.name = name
        self.ranking = ranking

    def search(self, query: str, k: int = 100):
        return self.ranking[:k]

    def stats(self):
        return {"backend": self.name}


def test_content_terms_drops_stopwords():
    assert content_terms("Does aspirin reduce the risk of heart attack?") == [
        "aspirin",
        "reduce",
        "risk",
        "heart",
        "attack",
    ]


def test_build_evidence_numbers_and_dedupes():
    hits = [("d1", 3.0), ("d2", 2.0), ("d3", 1.0)]
    evidence = build_evidence(hits, TEXTS)
    assert [e.marker for e in evidence] == [1, 2]
    assert evidence[0].doc_id == "d1"
    assert evidence[1].doc_id == "d3"  # d2 is a duplicate of d1
    assert evidence[1].rank == 3  # rank keeps the retrieval position


def test_build_evidence_respects_budget():
    evidence = build_evidence([("d1", 1.0), ("d3", 0.5)], TEXTS, max_chars=80)
    assert len(evidence) == 1


def test_extractive_answer_cites_markers():
    evidence = build_evidence([("d1", 1.0), ("d3", 0.5)], TEXTS)
    answer = extractive_answer("does aspirin reduce heart attack risk", evidence)
    assert "[1]" in answer
    assert "aspirin" in answer.lower()


def test_extractive_answer_stays_in_the_top_passage():
    # Passage 2 matches the query words better, but the retriever ranked passage
    # 1 first and the writer must not second-guess the ranking.
    texts = {
        "a": "Aspirin is a common drug used for pain relief in adults.",
        "b": "Aspirin reduces the risk of heart attack and stroke.",
    }
    evidence = build_evidence([("a", 9.0), ("b", 1.0)], texts)
    answer = extractive_answer("does aspirin reduce heart attack risk", evidence)
    assert "[1]" in answer
    assert "[2]" not in answer


def test_extractive_answer_falls_back_when_top_passage_has_no_match():
    texts = {
        "a": "Completely unrelated text about weather.",
        "b": "Aspirin reduces the risk of heart attack.",
    }
    evidence = build_evidence([("a", 9.0), ("b", 1.0)], texts)
    answer = extractive_answer("aspirin heart attack", evidence)
    assert answer.startswith("Aspirin")
    assert "[2]" in answer


def test_coverage_is_fraction_of_query_terms():
    evidence = build_evidence([("d3", 1.0)], TEXTS)
    coverage = evidence_coverage("statins cholesterol", evidence)
    assert coverage == 1.0
    assert evidence_coverage("aspirin heart attack", evidence) == 0.0


def test_answerer_returns_insufficient_for_unrelated_query():
    answerer = Answerer({"bm25": StubRetriever("bm25", [("d1", 1.0)])}, TEXTS)
    result = answerer.answer("quantum chromodynamics lattice", mode="bm25")
    assert result.insufficient
    assert result.method == "none"
    assert "No supporting evidence" in result.answer


def test_low_coverage_is_refused():
    # One shared word out of five is not an answer about the question asked.
    answerer = Answerer({"bm25": StubRetriever("bm25", [("d3", 1.0)])}, TEXTS)
    result = answerer.answer("do statins reduce heart attack deaths in adults")
    assert result.coverage < answerer.min_coverage
    assert result.insufficient
    assert result.method == "none"
    assert any("minimum" in note for note in result.notes)


def test_answerer_default_is_extractive_with_citations():
    answerer = Answerer(
        {"hybrid": StubRetriever("hybrid", [("d1", 0.9), ("d3", 0.4)])}, TEXTS
    )
    result = answerer.answer("does aspirin reduce heart attack risk")
    assert result.method == "extractive"
    assert result.cited == [1]
    assert result.evidence[0].doc_id == "d1"
    assert result.latency_ms >= 0


def test_llm_markers_are_validated():
    def fake_llm(query, evidence):
        return "Aspirin thins the blood [1] and statins help [7]."

    answerer = Answerer({"hybrid": StubRetriever("hybrid", [("d1", 1.0)])}, TEXTS, llm=fake_llm)
    result = answerer.answer("aspirin heart attack")
    assert result.method == "ollama"
    assert result.cited == [1]
    assert "[7]" not in result.answer


def test_unmarked_llm_output_falls_back_to_extractive():
    answerer = Answerer(
        {"hybrid": StubRetriever("hybrid", [("d1", 1.0)])},
        TEXTS,
        llm=lambda query, evidence: "Aspirin helps the heart.",
    )
    result = answerer.answer("aspirin heart attack")
    assert result.method == "extractive"
    assert any("no valid passage" in note for note in result.notes)


def test_llm_refusal_falls_back_to_extractive():
    answerer = Answerer(
        {"hybrid": StubRetriever("hybrid", [("d1", 1.0)])},
        TEXTS,
        llm=lambda query, evidence: "insufficient evidence",
    )
    result = answerer.answer("aspirin heart attack")
    assert result.method == "extractive"
    assert result.cited == [1]


def test_unknown_mode_raises_key_error():
    answerer = Answerer({"bm25": StubRetriever("bm25", [("d1", 1.0)])}, TEXTS)
    with pytest.raises(KeyError):
        answerer.answer("aspirin", mode="dense")
