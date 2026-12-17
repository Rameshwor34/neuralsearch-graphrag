"""A free, CPU-friendly extractive reader for end-to-end QA scores.

Multi-hop papers report answer EM/F1 from an LLM reader (HippoRAG 2 uses
Llama-3.3-70B). That needs paid compute. This reader instead runs a small
extractive QA model over the top-k retrieved passages and returns the span with
the highest score, so EM and F1 can be compared *between retrievers* at no cost.
The absolute numbers are not comparable with LLM readers: an extractive model
cannot answer yes/no questions or compose an answer from two passages, and the
report says so.

The model is loaded lazily through ``transformers`` (``AutoModelForQuestionAnswering``,
decoded here because transformers 5 dropped the question-answering pipeline);
tests pass a fake ``qa`` callable instead.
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
            self._qa = _span_model(self.model, self.batch_size)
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


def best_span(starts: Any, ends: Any, max_answer: int = 30) -> tuple[int, int, float]:
    """Indices ``(i, j)`` maximising ``starts[i] + ends[j]`` with ``i <= j < i + max_answer``."""
    import numpy as np

    s = np.asarray(starts, dtype=float)
    e = np.asarray(ends, dtype=float)
    n = len(s)
    if n == 0 or len(e) != n:
        raise ValueError("start and end logits must be non-empty and the same length")
    grid = s[:, None] + e[None, :]
    rows, cols = np.indices((n, n))
    grid[(cols < rows) | (cols - rows >= max_answer)] = -np.inf
    best = int(np.argmax(grid))
    i, j = divmod(best, n)
    return i, j, float(grid[i, j])


def _span_model(
    model_name: str, batch_size: int, max_length: int = 384, max_answer: int = 30
) -> QAFunction:
    """Best-span decoding for an extractive QA model, one score per context.

    The score is the start plus end logit of the best valid span (end not
    before start, at most ``max_answer`` tokens, inside the context), which is
    comparable across contexts of the same question.
    """
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    model.eval()

    def run(question: str, contexts: Sequence[str]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for start in range(0, len(contexts), batch_size):
            chunk = list(contexts[start : start + batch_size])
            enc = tokenizer(
                [question] * len(chunk),
                chunk,
                truncation="only_second",
                max_length=max_length,
                padding=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping")
            with torch.no_grad():
                out = model(**enc)
            for row, context in enumerate(chunk):
                ids = enc.sequence_ids(row)
                inside = [i for i, sid in enumerate(ids) if sid == 1]
                if not inside:
                    results.append({"answer": "", "score": float("-inf")})
                    continue
                lo, hi = inside[0], inside[-1]
                i, j, span_score = best_span(
                    out.start_logits[row, lo : hi + 1].numpy(),
                    out.end_logits[row, lo : hi + 1].numpy(),
                    max_answer,
                )
                char_start = int(offsets[row, lo + i, 0])
                char_end = int(offsets[row, lo + j, 1])
                results.append({"answer": context[char_start:char_end], "score": span_score})
        return results

    return run
