"""Tests for the answer-faithfulness evaluation harness.

Uses stub retrievers and an in-memory Answerer so no model, dataset or network
is needed. Verifies the scoring output shape and that faithfulness/citation
precision/answer metrics are computed.
"""

from __future__ import annotations

from neuralsearch.rag.answer import Answerer
from neuralsearch.rag.evaluate import score_answer


class StubRetriever:
    def __init__(self, ranking: list[tuple[str, float]]) -> None:
        self.ranking = ranking

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        return self.ranking[:k]


def test_score_answer_shape_and_metrics() -> None:
    texts = {
        "d1": "aspirin reduces the risk of heart attack in adults.",
        "d2": "statins lower cholesterol.",
    }
    retrievers = {
        "bm25": StubRetriever([("d1", 2.0), ("d2", 1.0)]),
    }
    answerer = Answerer(retrievers, texts)
    answer = answerer.answer("does aspirin reduce heart attack risk", mode="bm25", k=5)
    assert not answer.insufficient
    assert "[1]" in answer.answer
    qrels = {"d1": 1}
    row = score_answer(answer, qrels, ["aspirin reduces the risk of heart attack"])
    assert row["query"] == "does aspirin reduce heart attack risk"
    assert row["mode"] == "bm25"
    assert row["refusal"] is False
    assert row["citations"] >= 1
    assert row["cited_precision"] == 1.0  # d1 is relevant
    assert row["gold_in_evidence"] is True
    assert row["coverage"] > 0
    assert row["faithfulness"] == 1.0  # extractive copies sentences
    assert isinstance(row["em"], float) and 0.0 <= row["em"] <= 1.0
    assert isinstance(row["f1"], float) and 0.0 <= row["f1"] <= 1.0
    assert isinstance(row["contains"], float) and 0.0 <= row["contains"] <= 1.0
    assert row["answer_in_evidence"] is True


def test_refusal_has_no_citations_and_null_precision() -> None:
    texts = {"d1": "penguins eat fish."}
    retrievers = {"bm25": StubRetriever([("d1", 0.1)])}
    answerer = Answerer(retrievers, texts, min_coverage=0.5)
    answer = answerer.answer("does aspirin reduce heart attack risk", mode="bm25", k=5)
    assert answer.insufficient
    qrels = {"d1": 1}
    row = score_answer(answer, qrels, ["yes"])
    assert row["refusal"] is True
    assert row["citations"] == 0
    assert row["cited_precision"] is None
    assert row["gold_in_evidence"] is True  # retriever found it; writer refused on coverage


def test_answer_metrics_against_gold() -> None:
    texts = {"d1": "the capital of france is paris."}
    retrievers = {"bm25": StubRetriever([("d1", 2.0)])}
    answerer = Answerer(retrievers, texts)
    answer = answerer.answer("what is the capital of france", mode="bm25", k=5)
    qrels = {"d1": 1}
    row = score_answer(answer, qrels, ["paris"])
    assert row["em"] in (0.0, 1.0)
    assert 0.0 <= row["f1"] <= 1.0


def test_summarise_aggregates() -> None:
    from neuralsearch.rag.evaluate import summarise

    rows = [
        {
            "refusal": False,
            "citations": 1,
            "cited_precision": 1.0,
            "gold_in_evidence": True,
            "coverage": 0.8,
            "faithfulness": 1.0,
            "withheld": 0,
            "latency_ms": 10.0,
            "method": "extractive",
            "em": 1.0,
            "f1": 1.0,
            "contains": 1.0,
            "answer_in_evidence": True,
        },
        {
            "refusal": True,
            "citations": 0,
            "cited_precision": None,
            "gold_in_evidence": False,
            "coverage": 0.2,
            "faithfulness": None,
            "withheld": 0,
            "latency_ms": 5.0,
            "method": "none",
            "em": 0.0,
            "f1": 0.0,
            "contains": 0.0,
            "answer_in_evidence": False,
        },
    ]
    summary = summarise(rows)
    assert summary["queries"] == 2
    assert summary["answered"] == 1
    assert summary["refused"] == 1
    assert summary["refusal_rate"] == 0.5
    assert summary["mean_cited_precision"] == 1.0
    assert summary["gold_in_evidence_rate"] == 0.5
    assert summary["mean_coverage"] == 0.5
    assert summary["mean_faithfulness"] == 1.0
    assert summary["answer_queries"] == 2
    assert summary["exact_match"] == 0.5
    assert summary["f1"] == 0.5
