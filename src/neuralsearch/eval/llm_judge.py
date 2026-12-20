"""LLM-as-judge answer evaluation.

The current evaluation measures citation precision and lexical faithfulness, but
not whether an answer actually answers the question against reference answers.
This module adds a judge-driven correctness score:

* ``answer_correctness`` -- does the answer match the reference answer?
  (exact, partial, wrong) with a one-sentence justification
* ``citation_grounding`` -- does every claim in the answer trace to a cited
  passage? (the existing lexical faithfulness, kept for comparison)
* ``refusal_appropriateness`` -- when the answer says "insufficient evidence",
  was that right given the reference?

The judge is any callable ``(prompt) -> str`` (Ollama, OpenAI-compatible, etc.).
Results are written as one JSON record per question plus a summary, so they can
be added to the experiment registry like any other benchmark run.

Examples::

    from neuralsearch.eval.llm_judge import JudgeEvaluator
    from neuralsearch.rag.answer import OllamaClient

    judge = OllamaClient(model="llama3.2")
    evaluator = JudgeEvaluator(judge)
    record = evaluator.evaluate(
        question="which drug treats the disease that X causes?",
        answer="Drug Y treats it.",
        reference="Drug Y is the treatment.",
        citations=[1],
        evidence=["Drug Y treats disease Z. [1]"],
    )
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

_CORRECTNESS_PROMPT = (
    "You are a strict answer-quality judge. Compare the candidate answer to the "
    "reference answer for the question below. Reply with exactly one line:\n"
    "CORRECT | <one-sentence justification>\n"
    "PARTIAL | <one-sentence justification>\n"
    "WRONG   | <one-sentence justification>\n\n"
    "Question: {question}\n"
    "Reference: {reference}\n"
    "Candidate: {candidate}\n"
    "Judgment:"
)

_REFUSAL_PROMPT = (
    "You are a strict judge. The candidate answer claims there is insufficient "
    "evidence to answer the question. Decide whether that refusal is appropriate "
    "given the reference answer. Reply with exactly one line:\n"
    "APPROPRIATE | <one-sentence justification>\n"
    "INAPPROPRIATE | <one-sentence justification>\n\n"
    "Question: {question}\n"
    "Reference: {reference}\n"
    "Candidate: {candidate}\n"
    "Judgment:"
)


@dataclass
class Judgment:
    """One judge decision with label and justification."""

    label: str
    justification: str
    score: float


@dataclass
class EvaluationRecord:
    """One evaluated question-answer pair."""

    question: str
    answer: str
    reference: str
    correctness: Judgment
    citation_grounding: float
    refusal_appropriate: bool | None
    citations: list[int]
    evidence: list[str]


def _parse_judgment(text: str) -> Judgment:
    """Parse ``LABEL | justification`` into a Judgment."""
    text = text.strip()
    if "|" in text:
        label, _, justification = text.partition("|")
    else:
        label, justification = text, ""
    label = label.strip().upper()
    justification = justification.strip()
    score = {
        "CORRECT": 1.0,
        "PARTIAL": 0.5,
        "WRONG": 0.0,
        "APPROPRIATE": 1.0,
        "INAPPROPRIATE": 0.0,
    }.get(label, 0.0)
    return Judgment(label=label, justification=justification, score=score)


class JudgeEvaluator:
    """Evaluate answers with an LLM judge against reference answers."""

    def __init__(
        self,
        judge: Any,
        correctness_prompt: str = _CORRECTNESS_PROMPT,
        refusal_prompt: str = _REFUSAL_PROMPT,
    ) -> None:
        self.judge = judge
        self.correctness_prompt = correctness_prompt
        self.refusal_prompt = refusal_prompt

    def _call(self, prompt: str) -> str:
        if callable(self.judge):
            result = self.judge(prompt)
        else:
            result = self.judge.complete(prompt)
        return str(result or "")

    def correctness(self, question: str, candidate: str, reference: str) -> Judgment:
        prompt = self.correctness_prompt.format(
            question=question, reference=reference, candidate=candidate
        )
        return _parse_judgment(self._call(prompt))

    def refusal_judgment(self, question: str, candidate: str, reference: str) -> Judgment:
        prompt = self.refusal_prompt.format(
            question=question, reference=reference, candidate=candidate
        )
        return _parse_judgment(self._call(prompt))

    def evaluate(
        self,
        question: str,
        answer: str,
        reference: str,
        citations: list[int] | None = None,
        evidence: list[str] | None = None,
    ) -> EvaluationRecord:
        """Evaluate one answer against one reference."""
        citations = citations or []
        evidence = evidence or []
        correct = self.correctness(question, answer, reference)
        grounding = _lexical_grounding(answer, evidence)
        refusal = None
        lowered = answer.lower()
        if not answer.strip() or "insufficient" in lowered or "no supporting evidence" in lowered:
            refusal = self.refusal_judgment(question, answer, reference)
        return EvaluationRecord(
            question=question,
            answer=answer,
            reference=reference,
            correctness=correct,
            citation_grounding=grounding,
            refusal_appropriate=refusal.label == "APPROPRIATE" if refusal else None,
            citations=citations,
            evidence=evidence,
        )

    def summarise(self, records: Sequence[EvaluationRecord]) -> dict[str, Any]:
        if not records:
            return {"queries": 0}
        correct_scores = [r.correctness.score for r in records]
        grounding_scores = [r.citation_grounding for r in records]
        refusals = [r for r in records if r.refusal_appropriate is not None]
        n = len(correct_scores)
        n_correct = sum(1 for s in correct_scores if s >= 1.0)
        n_partial = sum(1 for s in correct_scores if 0.0 < s < 1.0)
        n_wrong = sum(1 for s in correct_scores if s == 0.0)
        return {
            "queries": len(records),
            "mean_correctness": round(sum(correct_scores) / n, 4),
            "correct_share": round(n_correct / n, 4),
            "partial_share": round(n_partial / n, 4),
            "wrong_share": round(n_wrong / n, 4),
            "mean_citation_grounding": round(sum(grounding_scores) / n, 4),
            "refusal_appropriate_share": (
                round(sum(1 for r in refusals if r.refusal_appropriate) / len(refusals), 4)
                if refusals
                else None
            ),
            "distribution": {
                "correct": n_correct,
                "partial": n_partial,
                "wrong": n_wrong,
            },
        }


def _lexical_grounding(answer: str, evidence: list[str]) -> float:
    """Share of answer content words found in the cited evidence (lexical proxy)."""
    if not answer.strip():
        return 0.0
    from neuralsearch.lexical.stem import light_stem
    from neuralsearch.lexical.tokenizer import tokenize

    answer_words = {light_stem(w) for w in tokenize(answer, min_len=2)}
    if not answer_words:
        return 0.0
    evidence_words: set[str] = set()
    for text in evidence:
        evidence_words |= {light_stem(w) for w in tokenize(text, min_len=2)}
    if not evidence_words:
        return 0.0
    return round(len(answer_words & evidence_words) / len(answer_words), 4)
