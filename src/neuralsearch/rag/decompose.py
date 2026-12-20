"""Multi-hop query decomposition and iterative retrieval.

Complex questions ("which drug treats the disease that X causes?") need multiple
retrieval hops: the first passage names an intermediate entity, and a second
passage connects that entity to the answer. Single-pass retrieval returns only
documents matching the *surface* query terms, so multi-hop questions fail.

Two modules close the gap:

* :mod:`neuralsearch.rag.decompose` -- ``DecomposeAnswerer`` breaks one question
  into sub-questions, retrieves for each, and synthesises an answer whose
  citation markers point into the merged evidence list.
* ``IterativeRetriever`` in this module -- an explicit retrieve → reason →
  retrieve → answer loop (Self-RAG / FLARE pattern). Each round scores whether
  the evidence suffices; if not, it rewrites the query and retrieves again.

Both integrate with the existing :class:`neuralsearch.rag.answer.Answerer` and
the API ``/answer`` flow, so they work with any loaded mode (bm25, dense,
hybrid, graph, colbert).

Examples::

    from neuralsearch.rag.decompose import DecomposeAnswerer, IterativeRetriever

    service = ...  # neuralsearch.api.service.SearchService
    decomposer = DecomposeAnswerer(service._answerer, service.retrievers, service.texts)
    answer = decomposer.answer("which drug treats the disease that X causes?", mode="hybrid")

    iterative = IterativeRetriever(service.retrievers, service.texts, max_rounds=3)
    answer = iterative.answer("which drug treats the disease that X causes?", mode="hybrid")
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from neuralsearch.rag.answer import Answer, Answerer, Evidence

_SUBQUESTION = re.compile(r"^\s*\d+\.\s*(.+?)\s*$", re.MULTILINE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_MARKER = re.compile(r"\[(\d+)\]")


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
        if any(w in lower for w in (" and ", " or ", " that ", " which ", " who ", " because ")):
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

    def answer(self, question: str, mode: str | None = None, k: int = 20) -> Answer:
        """Decompose, answer each sub-question, and fuse into one answer."""
        mode = mode or ("hybrid" if "hybrid" in self.retrievers else next(iter(self.retrievers)))
        subquestions = self._subquestions(question)
        if len(subquestions) <= 1:
            return self.answerer.answer(question, mode=mode, k=k)

        hop_answers: list[Answer] = []
        notes: list[str] = [f"decomposed into {len(subquestions)} sub-questions"]
        for sub in subquestions:
            ans = self.answerer.answer(sub, mode=mode, k=k)
            hop_answers.append(ans)
            if ans.notes:
                notes.append(f"[{sub}] {'; '.join(ans.notes)}")

        # Each hop numbered its own evidence from 1. Merge the evidence and
        # rewrite every hop's markers so they point at the merged list; a
        # passage reused by two hops keeps one number.
        merged_evidence: list[Evidence] = []
        marker_by_doc: dict[str, int] = {}
        remapped: list[tuple[Answer, str]] = []
        for ans in hop_answers:
            mapping: dict[int, int] = {}
            for item in ans.evidence:
                marker = marker_by_doc.get(item.doc_id)
                if marker is None:
                    marker = len(merged_evidence) + 1
                    marker_by_doc[item.doc_id] = marker
                    merged_evidence.append(replace(item, marker=marker))
                mapping[item.marker] = marker

            def remap_marker(match: re.Match[str], map_: dict[int, int] = mapping) -> str:
                old = int(match.group(1))
                return f"[{map_[old]}]" if old in map_ else ""

            text = _MARKER.sub(remap_marker, ans.answer or "")
            text = re.sub(r"\s{2,}", " ", text).strip()
            remapped.append((ans, text))

        # Synthesise: the best-covered answered hop keeps its full text; other
        # answered hops contribute unique cited sentences in their own words.
        active = [
            (ans, text)
            for ans, text in remapped
            if ans.method != "none" and text and _MARKER.search(text)
        ]
        parts: list[str] = []
        seen_sentences: set[str] = set()
        best_ans: Answer | None = None
        if active:
            best_ans, best_text = max(active, key=lambda pair: pair[0].coverage)
            parts.append(best_text)
            seen_sentences.update(_SENTENCE.split(best_text))
            for ans, text in remapped:
                if ans is best_ans or ans.method == "none" or not text:
                    continue
                for sentence in _SENTENCE.split(text):
                    sentence = sentence.strip()
                    if not sentence or sentence in seen_sentences or not _MARKER.search(sentence):
                        continue
                    seen_sentences.add(sentence)
                    parts.append(sentence)

        combined = " ".join(parts)
        method = "decompose" if combined else "none"
        if not combined:
            combined = "No supporting evidence found in the corpus for this question."

        cited = sorted({int(m) for m in _MARKER.findall(combined)})
        coverage = max((a.coverage for a in hop_answers), default=0.0)
        return Answer(
            query=question,
            mode=mode,
            answer=combined,
            method=method,
            evidence=merged_evidence,
            coverage=coverage,
            cited=cited,
            notes=notes,
            faithfulness=best_ans.faithfulness if best_ans is not None else None,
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

    def answer(self, question: str, mode: str | None = None, k: int = 20) -> Answer:
        """Run the retrieve → reason → retrieve → answer loop."""
        mode = mode or ("hybrid" if "hybrid" in self.retrievers else next(iter(self.retrievers)))
        retriever = self.retrievers[mode]
        current = question
        notes: list[str] = []
        evidence: list[Evidence] = []
        coverage = 0.0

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
            # Answer from the evidence the loop ended with, through the same
            # Answerer guards (coverage threshold, LLM prompts, faithfulness).
            # A fixed retriever keeps one consistent marker numbering instead
            # of mixing the hop's evidence with a fresh retrieval's markers.
            fixed_hits = [(item.doc_id, item.score) for item in evidence]
            fixed = _FixedRetriever(mode, fixed_hits)
            answerer = Answerer(
                retrievers={**self.answerer.retrievers, mode: fixed},
                texts=self.answerer.texts,
                llm=self.answerer.llm,
                max_passages=self.answerer.max_passages,
                max_chars=self.answerer.max_chars,
                min_coverage=self.answerer.min_coverage,
                min_faithfulness=self.answerer.min_faithfulness,
                match=self.answerer.match,
            )
            answer = answerer.answer(question, mode=mode, k=k)
            answer.notes = notes + answer.notes
            return answer

        # Fallback extractive answer without an Answerer.
        from neuralsearch.rag.answer import extractive_answer

        final_coverage = self._coverage(question, evidence)
        if final_coverage < self.min_coverage:
            return Answer(
                query=question,
                mode=mode,
                answer="No supporting evidence found in the corpus for this question.",
                method="none",
                evidence=evidence,
                coverage=final_coverage,
                notes=notes,
            )
        combined = extractive_answer(question, evidence)
        if not combined:
            combined = "No supporting evidence found in the corpus for this question."
        cited = sorted({int(m) for m in re.findall(r"\[(\d{1,2})\]", combined)})
        return Answer(
            query=question,
            mode=mode,
            answer=combined,
            method="iterative" if cited else "none",
            evidence=evidence,
            coverage=final_coverage,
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
                Evidence(
                    marker=len(evidence) + 1,
                    doc_id=doc_id,
                    rank=rank,
                    score=float(score),
                    text=text,
                )
            )
        return evidence

    def _coverage(self, question: str, evidence: Sequence[Evidence]) -> float:
        from neuralsearch.rag.answer import evidence_coverage

        return evidence_coverage(question, evidence)


class _FixedRetriever:
    """Return a fixed ranked hit list; lets an Answerer read loop evidence."""

    def __init__(self, name: str, hits: Sequence[tuple[str, float]]) -> None:
        self.name = name
        self._hits = list(hits)

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        return self._hits[:k]

    def stats(self) -> dict[str, Any]:
        return {"backend": f"iterative+{self.name}", "hits": len(self._hits)}
