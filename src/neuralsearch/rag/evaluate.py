"""Scoring the answer layer when there is no labelled answer set.

BEIR ships relevance judgments, not reference answers. That is still enough to
answer one honest question about a citation-first RAG layer: **do the passages it
cites contain the documents the judges marked relevant?**

So this module scores four things per query:

* ``cited_precision`` -- share of cited passages whose doc_id is relevant in the
  qrels. A citation to an unjudged or irrelevant document is a false citation.
* ``gold_in_evidence`` -- whether at least one relevant document reached the
  numbered evidence at all. This separates "the retriever missed" from "the
  writer picked the wrong passage".
* ``refusal`` -- whether the layer declined to answer.
* ``faithfulness`` -- the share of each answer sentence's content words found in
  the passages that sentence cites (:func:`neuralsearch.rag.guard.faithfulness`).
  It needs no reference answer: it asks whether the prose stays on its own
  evidence. Extractive answers copy sentences and score 1.0, so the number
  matters for model-written answers.
* latency of the whole answer call, which includes retrieval.

Where the dataset ships reference answers (the multi-hop sets built by
``scripts/prepare_multihop.py``), each row also gets exact match, token F1 and
containment of the answer text, and ``answer_in_evidence``: whether a reference
answer occurs in the numbered passages at all (:mod:`neuralsearch.eval.answers`).

Faithfulness here is lexical. It catches invented facts and planted
instructions followed, not a reversal of meaning in the passage's own words.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from neuralsearch.eval.answers import answer_in_text
from neuralsearch.eval.answers import score as answer_score
from neuralsearch.rag.answer import Answer


def score_answer(
    answer: Answer,
    qrels: Mapping[str, int],
    gold_answers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Score one answer against the relevance judgments and, if given, reference answers."""
    relevant = {doc_id for doc_id, grade in qrels.items() if grade > 0}
    evidence_ids = [item.doc_id for item in answer.evidence]
    cited_ids = [
        item.doc_id for item in answer.evidence if item.marker in set(answer.cited) and item.doc_id
    ]
    cited_relevant = sum(1 for doc_id in cited_ids if doc_id in relevant)
    row: dict[str, Any] = {
        "query": answer.query,
        "mode": answer.mode,
        "method": answer.method,
        "refusal": answer.insufficient,
        "citations": len(cited_ids),
        "cited_precision": (cited_relevant / len(cited_ids)) if cited_ids else None,
        "gold_in_evidence": bool(relevant & set(evidence_ids)),
        "evidence": len(evidence_ids),
        "coverage": round(answer.coverage, 4),
        "faithfulness": (
            round(answer.faithfulness.score, 4) if answer.faithfulness is not None else None
        ),
        "withheld": sum(1 for item in answer.evidence if item.suspicious),
        "latency_ms": round(answer.latency_ms, 3),
    }
    if gold_answers:
        prediction = "" if answer.insufficient else answer.answer
        row.update(answer_score(prediction, gold_answers))
        row["answer_in_evidence"] = answer_in_text(
            gold_answers, [item.text for item in answer.evidence]
        )
    return row


def percentiles(values: Sequence[float], points: Sequence[float] = (50, 95)) -> dict[str, float]:
    """Nearest-rank percentiles; empty input gives zeros."""
    ordered = sorted(values)
    if not ordered:
        return {f"p{int(p)}": 0.0 for p in points}
    out: dict[str, float] = {}
    for point in points:
        # Nearest-rank: the smallest value whose rank covers the percentile.
        index = min(len(ordered) - 1, max(0, math.ceil(point / 100 * len(ordered)) - 1))
        out[f"p{int(point)}"] = round(ordered[index], 3)
    return out


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-query rows into the numbers a table can quote."""
    if not rows:
        return {"queries": 0}
    answered = [row for row in rows if not row["refusal"] and row["citations"] > 0]
    precisions = [row["cited_precision"] for row in answered if row["cited_precision"] is not None]
    return {
        "queries": len(rows),
        "answered": len(answered),
        "refused": sum(1 for row in rows if row["refusal"]),
        "refusal_rate": round(sum(1 for row in rows if row["refusal"]) / len(rows), 4),
        # Only answers that cite something can have citation precision; a refusal
        # is not a false citation and is reported separately above.
        "mean_cited_precision": (
            round(sum(precisions) / len(precisions), 4) if precisions else 0.0
        ),
        "gold_in_evidence_rate": round(
            sum(1 for row in rows if row["gold_in_evidence"]) / len(rows), 4
        ),
        "mean_coverage": round(sum(row["coverage"] for row in rows) / len(rows), 4),
        # Over answered queries only, as for citation precision.
        "mean_faithfulness": _mean(
            [row["faithfulness"] for row in answered if row.get("faithfulness") is not None]
        ),
        "passages_withheld": sum(row.get("withheld", 0) for row in rows),
        "latency": percentiles([row["latency_ms"] for row in rows]),
        "methods": _counts(row["method"] for row in rows),
        **_answer_summary(rows),
    }


def _answer_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Means of the reference-answer metrics over the rows that have them."""
    scored = [row for row in rows if "em" in row]
    if not scored:
        return {}
    return {
        "answer_queries": len(scored),
        "exact_match": _mean([row["em"] for row in scored]),
        "f1": _mean([row["f1"] for row in scored]),
        "answer_contained": _mean([row["contains"] for row in scored]),
        "answer_in_evidence_rate": _mean([float(row["answer_in_evidence"]) for row in scored]),
    }


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _counts(values: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return counts
