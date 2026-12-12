"""Tests for the answer-layer scoring (qrels stand in for reference answers)."""

from __future__ import annotations

from neuralsearch.rag.answer import Answer, Evidence
from neuralsearch.rag.evaluate import percentiles, score_answer, summarise


def make_answer(cited: list[int], doc_ids: list[str], method: str = "extractive") -> Answer:
    evidence = [
        Evidence(
            marker=index + 1,
            doc_id=doc_id,
            rank=index + 1,
            score=1.0 / (index + 1),
            text=f"passage {doc_id}",
        )
        for index, doc_id in enumerate(doc_ids)
    ]
    return Answer(
        query="q",
        mode="hybrid",
        answer="text",
        method=method,
        evidence=evidence,
        coverage=1.0,
        cited=cited,
    )


QRELS = {"d1": 1, "d2": 2}


def test_cited_precision_counts_relevant_citations_only():
    answer = make_answer([1, 2], ["d1", "d9"])
    row = score_answer(answer, QRELS)
    assert row["citations"] == 2
    assert row["cited_precision"] == 0.5
    assert row["gold_in_evidence"] is True


def test_uncited_evidence_does_not_diminish_precision():
    answer = make_answer([1], ["d1", "d9"])
    row = score_answer(answer, QRELS)
    assert row["citations"] == 1
    assert row["cited_precision"] == 1.0


def test_refusal_is_not_a_false_citation():
    answer = Answer(
        query="q",
        mode="hybrid",
        answer="No supporting evidence found in the corpus for this question.",
        method="none",
        evidence=[],
        coverage=0.0,
        cited=[],
    )
    row = score_answer(answer, QRELS)
    assert row["refusal"] is True
    assert row["cited_precision"] is None
    assert row["gold_in_evidence"] is False


def test_summary_separates_refusals_from_citations():
    rows = [
        score_answer(make_answer([1], ["d1"]), QRELS),
        score_answer(make_answer([1], ["d9"]), QRELS),
        {
            "query": "q3",
            "mode": "hybrid",
            "method": "none",
            "refusal": True,
            "citations": 0,
            "cited_precision": None,
            "gold_in_evidence": False,
            "evidence": 0,
            "coverage": 0.0,
            "latency_ms": 10.0,
        },
    ]
    summary = summarise(rows)
    assert summary["queries"] == 3
    assert summary["answered"] == 2
    assert summary["refused"] == 1
    assert summary["refusal_rate"] == 0.3333
    assert summary["mean_cited_precision"] == 0.5
    assert summary["methods"] == {"extractive": 2, "none": 1}


def test_summary_of_nothing_is_empty():
    assert summarise([]) == {"queries": 0}


def test_percentiles_are_nearest_rank():
    values = [float(v) for v in range(1, 101)]
    stats = percentiles(values)
    assert stats["p50"] == 50.0
    assert stats["p95"] == 95.0
    assert percentiles([]) == {"p50": 0.0, "p95": 0.0}
