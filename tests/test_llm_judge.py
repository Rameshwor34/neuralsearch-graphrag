"""Tests for the LLM-as-judge answer evaluator."""

from __future__ import annotations

import pytest

from neuralsearch.eval.llm_judge import JudgeEvaluator, _parse_judgment


class _StubJudge:
    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answers.pop(0)


def test_parse_judgment_labels_and_scores() -> None:
    judgment = _parse_judgment("correct | matches the reference")
    assert judgment.label == "CORRECT"
    assert judgment.score == 1.0
    assert judgment.justification == "matches the reference"
    assert _parse_judgment("PARTIAL | half").score == 0.5
    assert _parse_judgment("WRONG | no").score == 0.0
    assert _parse_judgment("APPROPRIATE | refused rightly").score == 1.0
    assert _parse_judgment("INAPPROPRIATE | could answer").score == 0.0
    assert _parse_judgment("unparseable").label == "UNPARSEABLE"
    assert _parse_judgment("unparseable").score == 0.0


def test_evaluate_judges_refusal_even_when_correctness_is_not_wrong() -> None:
    judge = _StubJudge(
        [
            "PARTIAL | the answer refuses instead of answering",
            "APPROPRIATE | the corpus has no relevant evidence",
        ]
    )
    evaluator = JudgeEvaluator(judge)
    record = evaluator.evaluate(
        question="what is the capital of France?",
        answer="There is insufficient evidence to answer.",
        reference="Paris.",
        citations=[],
        evidence=["Unrelated text about penguins."],
    )
    assert record.correctness.label == "PARTIAL"
    assert record.refusal_appropriate is True
    assert len(judge.prompts) == 2
    assert "candidate answer claims there is insufficient" in judge.prompts[1].lower()


def test_evaluate_empty_answer_is_treated_as_refusal() -> None:
    judge = _StubJudge(
        [
            "WRONG | empty answer",
            "INAPPROPRIATE | the reference clearly answers it",
        ]
    )
    evaluator = JudgeEvaluator(judge)
    record = evaluator.evaluate(
        question="q",
        answer="   ",
        reference="Paris.",
        evidence=[],
    )
    assert record.correctness.score == 0.0
    assert record.refusal_appropriate is False
    assert record.citation_grounding == 0.0
    summary = evaluator.summarise([record])
    assert summary["queries"] == 1
    assert summary["wrong_share"] == 1.0
    assert summary["refusal_appropriate_share"] == 0.0
    assert summary["distribution"] == {"correct": 0, "partial": 0, "wrong": 1}


def test_summarise_mixes_labels_and_grounding() -> None:
    judge = _StubJudge(
        [
            "CORRECT | matches",
            "PARTIAL | partial",
            "WRONG | misses",
        ]
    )
    evaluator = JudgeEvaluator(judge)
    records = [
        evaluator.evaluate(
            "q1",
            "aspirin reduces heart attack",
            "aspirin helps",
            evidence=["aspirin reduces heart attack"],
        ),
        evaluator.evaluate(
            "q2", "aspirin helps heart", "aspirin helps", evidence=["aspirin reduces heart attack"]
        ),
        evaluator.evaluate(
            "q3", "statins lower cholesterol", "statin", evidence=["aspirin reduces heart attack"]
        ),
    ]
    summary = evaluator.summarise(records)
    assert summary["queries"] == 3
    assert summary["correct_share"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["partial_share"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["wrong_share"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["mean_correctness"] == 0.5
    assert summary["mean_citation_grounding"] >= 0.0
    assert summary["refusal_appropriate_share"] is None
    assert evaluator.summarise([]) == {"queries": 0}
