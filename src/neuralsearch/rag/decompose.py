"""Multi-hop query decomposition and iterative retrieval.

Complex questions ("which drug treats the disease that X causes?") need multiple
retrieval hops: the first passage names an intermediate entity, and a second
passage connects that entity to the answer. Single-pass retrieval returns only
documents matching the *surface* query terms, so multi-hop questions fail.

Two modules close the gap:

* :mod:`neuralsearch.rag.decompose` -- breaks one question into sub-questions,
  retrieves for each, and synthesises an answer with citations from every hop.
* :mod:`neuralsearch.rag.iterative` -- an explicit retrieve → reason → retrieve
  → answer loop (Self-RAG / FLARE pattern). Each round scores whether the
  evidence suffices; if not, it rewrites the query and retrieves again.

Both integrate with the existing :class:`neuralsearch.rag.answer.Answerer` and
the API ``/answer`` flow, so they work with any loaded mode (bm25, dense,
hybrid, graph, colbert).

Examples::

    from neuralsearch.rag.decompose import DecomposeAnswerer
    from neuralsearch.rag.iterative import IterativeRetriever

    service = ...  # neuralsearch.api.service.SearchService
    decomposer = DecomposeAnswerer(service._answerer, service.retrievers, service.texts)
    answer = decomposer.answer("which drug treats the disease that X causes?", mode="hybrid")

    iterative = IterativeRetriever(service.retrievers, service.texts, max_rounds=3)
    answer = iterative.answer("which drug treats the disease that X causes?", mode="hybrid")
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from neuralsearch.rag.answer import Answer, Answerer, Evidence

_SUBQUESTION = re.compile(r"^\s*\d+\.\s*(.+?)\s*$", re.MULTILINE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _default_decompose(question: str) -> list[str]:
    """Heuristic decomposition without a model.

    Splits on question words and conjunctions so each clause becomes its own
    retrieval target. Falls back to the original question when nothing splits.
    """
    parts: list[str] = []
    for chunk in _SENTENCE.split(question):
        chunk = chunk.strip()
        if not chunk:
            continue
        lower = chunk.lower()
        if any(
            w in lower for w in (" and ", " or ", " that ", " which ", " who ", " because ")
        ):
            for piece in re.split(r"\s+(?:and|or|that|which|who|because)\s+", chunk, maxsplit=1):
                piece = piece.strip()
                if piece and piece not in parts:
                    parts.append(piece)
        else:
            parts.append(chunk)
    if not parts:
        parts = [question]
    return parts


class DecomposeAnswerer:
    """Answer a question by decomposing it into sub-questions.

    Each sub-question is answered independently through the underlying
    :class:`Answerer`, then the per-hop answers and their cited evidence are
    fused into one answer. Citations keep their original markers per hop, so a
    reader can trace every claim back to a real passage.
    """

    def __init__(
        self,
        answerer: Answerer,
        retrievers: Mapping[str, Any],
        texts: Mapping[str, str],
        decompose_fn: Any = None,
        max_subquestions: int = 4,
        label: str = "decompose",
    ) -> None:
        self.answerer = answerer
        self.retrievers = dict(retrievers)
        self.texts = dict(texts)
        self.decompose_fn = decompose_fn or _default_decompose
        self.max_subquestions = max_subquestions
        self.label = label

    def name(self) -> str:
        return self.label

    def _subquestions(self, question: str) -> list[str]:
        parts = self.decompose_fn(question)
        seen: list[str] = []
        for part in parts:
            part = part.strip()
            if part and part not in seen and len(seen) < self.max_subquestions:
                seen.append(part)
        if not seen:
            seen = [question]
        return seen

    def answer(
        self, question: str, mode: str | None = None, k: int = 20
    ) -> Answer:
        """Decompose, answer each sub-question, and fuse into one answer."""
        mode = mode or ("hybrid" if "hybrid" in self.retrievers else next(iter(self.retrievers)))
        subquestions = self._subquestions(question)
        if len(subquestions) <= 1:
            return self.answerer.answer(question, mode=mode, k=k)

        hop_answers: list[Answer] = []
        all_evidence: list[Evidence] = []
        notes: list[str] = [f"decomposed into {len(subquestions)} sub-questions"]
        for sub in subquestions:
            ans = self.answerer.answer(sub, mode=mode, k=k)
            hop_answers.append(ans)
            for item in ans.evidence:
                if item.doc_id not in {e.doc_id for e in all_evidence}:
                    all_evidence.append(item)
            if ans.notes:
                notes.append(f"[{sub}] {'; '.join(ans.notes)}")

        # Synthesise: prefer the hop with the best coverage, then append
        # unique cited sentences from the others, each keeping its marker.
        best = max(hop_answers, key=lambda a: a.coverage) if hop_answers else None
        parts: list[str] = []
        cited: list[int] = []
        if best and best.answer and best.method != "none":
            parts.append(best.answer)
            cited.extend(best.cited)
        for ans in hop_answers:
            if ans is best:
                continue
            for sentence in _SENTENCE.split(ans.answer):
                sentence = sentence.strip()
                if not sentence:
                    continue
                markers = [m for m in ans.cited]
                for m in markers:
                    if m not in cited:
                        cited.append(m)
                        parts.append(f"{sentence} [{m}]")
                        break

        combined = " ".join(parts) if parts else ""
        all_refused = all(a.method == "none" for a in hop_answers)
        method = "decompose" if combined and not all_refused else "none"
        if not combined or all_refused:
            combined = "No supporting evidence found in the corpus for this question."
            method = "none"

        coverage = max((a.coverage for a in hop_answers), default=0.0)
        return Answer(
            query=question,
            mode=mode,
            answer=combined,
            method=method,
            evidence=all_evidence,
            coverage=coverage,
            cited=sorted(set(cited)),
            notes=notes,
            faithfulness=best.faithfulness if best else None,
        )


class IterativeRetriever:
    """Retrieve → reason → retrieve → answer loop.

    Each round:
    1. Retrieves evidence for the current query.
    2. Scores whether the evidence covers the question (coverage).
    3. If coverage is sufficient, answers.
    4. Otherwise rewrites the query to target the missing terms and retrieves
       again, up to ``max_rounds``.

    This is the Self-RAG / FLARE pattern: the system decides when it has enough
    evidence instead of answering from the first retrieval.
    """

    def __init__(
        self,
        retrievers: Mapping[str, Any],
        texts: Mapping[str, str],
        answerer: Answerer | None = None,
        max_rounds: int = 3,
        min_coverage: float = 0.7,
        label: str = "iterative",
    ) -> None:
        self.retrievers = dict(retrievers)
        self.texts = dict(texts)
        self.answerer = answerer
        self.max_rounds = max(1, max_rounds)
        self.min_coverage = min_coverage
        self.label = label

    def name(self) -> str:
        return self.label

    def _missing_terms(self, question: str, evidence: Sequence[Evidence]) -> list[str]:
        from neuralsearch.rag.answer import content_terms

        found: set[str] = set()
        for item in evidence:
            found |= set(content_terms(item.text))
        wanted = set(content_terms(question))
        return sorted(wanted - found)

    def _rewrite(self, question: str, missing: list[str]) -> str:
        if not missing:
            return question
        extra = " ".join(missing[:6])
        return f"{question} ({extra})"

    def answer(
        self, question: str, mode: str | None = None, k: int = 20
    ) -> Answer:
        """Run the retrieve → reason → retrieve → answer loop."""
        mode = mode or ("hybrid" if "hybrid" in self.retrievers else next(iter(self.retrievers)))
        retriever = self.retrievers[mode]
        current = question
        notes: list[str] = []
        evidence: list[Evidence] = []
        coverage = 0.0
        answer = None

        for round_no in range(1, self.max_rounds + 1):
            hits = retriever.search(current, k=max(k, 6))
            evidence = self._build_evidence(hits)
            coverage = self._coverage(current, evidence)
            notes.append(f"round {round_no}: coverage {coverage:.0%}")
            if coverage >= self.min_coverage or round_no == self.max_rounds:
                break
            missing = self._missing_terms(current, evidence)
            if not missing:
                break
            current = self._rewrite(question, missing)
            notes.append(f"missing terms: {', '.join(missing[:4])}")

        if self.answerer is not None:
            answer = self.answerer.answer(question, mode=mode, k=k)
            # Fuse iterative evidence into the answer's evidence list.
            for item in evidence:
                if item.doc_id not in {e.doc_id for e in answer.evidence}:
                    answer.evidence.append(item)
            answer.coverage = max(answer.coverage, coverage)
            answer.notes = notes + answer.notes
            return answer

        # Fallback extractive answer without an Answerer.
        from neuralsearch.rag.answer import extractive_answer

        combined = extractive_answer(question, evidence)
        if not combined:
            combined = "No supporting evidence found in the corpus for this question."
        cited = sorted({int(m) for m in re.findall(r"\[(\d{1,2})\]", combined)})
        return Answer(
            query=question,
            mode=mode,
            answer=combined,
            method="iterative" if coverage >= self.min_coverage else "none",
            evidence=evidence,
            coverage=coverage,
            cited=cited,
            notes=notes,
        )

    # ------------------------------------------------------------------ helpers
    def _build_evidence(self, hits: Sequence[tuple[str, float]]) -> list[Evidence]:
        evidence: list[Evidence] = []
        for rank, (doc_id, score) in enumerate(hits, start=1):
            text = (self.texts.get(doc_id) or "").strip()
            if not text:
                continue
            evidence.append(
                Evidence(marker=rank, doc_id=doc_id, rank=rank, score=float(score), text=text)
            )
        return evidence

    def _coverage(self, question: str, evidence: Sequence[Evidence]) -> float:
        from neuralsearch.rag.answer import evidence_coverage

        return evidence_coverage(question, evidence)
