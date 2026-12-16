"""A free, CPU-friendly extractive reader for end-to-end QA scores.

Multi-hop papers report answer EM/F1 from an LLM reader (HippoRAG 2 uses
Llama-3.3-70B). That needs paid compute. This reader instead runs a small
extractive QA model over the top-k retrieved passages and returns the span with
the highest score, so EM and F1 can be compared *between retrievers* at no cost.
The absolute numbers are not comparable with LLM readers: an extractive model
cannot answer yes/no questions or compose an answer from two passages, and the
report says so.

The model is loaded lazily through ``transformers``; tests pass a fake ``qa``
callable instead.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_READER = "deepset/roberta-base-squad2"

QAFunction = Callable[[str, Sequence[str]], list[dict[str, Any]]]


@dataclass
class Reading:
    """The reader's answer for one question."""

    answer: str
    score: float
    passage: int  # index into the passages that were read, -1 when none

    def as_dict(self) -> dict[str, Any]:
        return {"answer": self.answer, "score": round(self.score, 4), "passage": self.passage}


class ExtractiveReader:
    """Pick the best answer span across the top-k passages."""

    def __init__(
        self,
        model: str = DEFAULT_READER,
        k: int = 5,
        max_chars: int = 2500,
        batch_size: int = 16,
        qa: QAFunction | None = None,
    ) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        self.model = model
        self.k = k
        self.max_chars = max_chars
        self.batch_size = batch_size
        self._qa = qa

    def _pipeline(self) -> QAFunction:
        if self._qa is None:
            from transformers import pipeline

            qa_pipe = pipeline("question-answering", model=self.model, device=-1)

            def run(question: str, contexts: Sequence[str]) -> list[dict[str, Any]]:
                inputs = [{"question": question, "context": text} for text in contexts]
                out = qa_pipe(inputs, batch_size=self.batch_size, handle_impossible_answer=False)
                return out if isinstance(out, list) else [out]

            self._qa = run
        return self._qa

    def read(self, question: str, passages: Sequence[str]) -> Reading:
        """Answer ``question`` from the first ``k`` passages."""
        contexts = [text[: self.max_chars] for text in passages[: self.k] if text.strip()]
        if not contexts:
            return Reading("", 0.0, -1)
        outputs = self._pipeline()(question, contexts)
        best_index, best = max(
            enumerate(outputs), key=lambda item: float(item[1].get("score", 0.0))
        )
        return Reading(
            str(best.get("answer", "")).strip(), float(best.get("score", 0.0)), best_index
        )
