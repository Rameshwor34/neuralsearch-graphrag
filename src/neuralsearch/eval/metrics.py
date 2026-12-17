"""Evaluation metrics and latency statistics.

Semantics follow the BEIR / ``pytrec_eval`` conventions:

* documents are ranked by descending score;
* gains use ``g(rel) = 2**rel - 1`` for nDCG, so binary and graded qrels both work;
* Recall@k and MRR@k treat every judged-relevant document (``rel > 0``) equally;
* a query with no judged relevant documents is skipped, never counted as zero.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

Run = Mapping[str, Mapping[str, float]]
Qrels = Mapping[str, Mapping[str, int]]

DEFAULT_K = (10, 100)


def _ranked(run_scores: Mapping[str, float], k: int | None = None) -> list[str]:
    ordered = sorted(run_scores.items(), key=lambda kv: (-kv[1], str(kv[0])))
    docs = [doc_id for doc_id, _ in ordered]
    return docs if k is None else docs[:k]


def ndcg_at_k(run_scores: Mapping[str, float], qrels: Mapping[str, int], k: int = 10) -> float:
    """Normalised discounted cumulative gain at ``k`` with exponential gains."""
    ideal_rels = sorted(qrels.values(), reverse=True)[:k]
    idcg = 0.0
    for rank, rel in enumerate(ideal_rels, start=1):
        idcg += (2**rel - 1) / math.log2(rank + 1)
    if idcg == 0.0:
        return 0.0

    dcg = 0.0
    for rank, doc_id in enumerate(_ranked(run_scores, k), start=1):
        rel = qrels.get(doc_id, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(rank + 1)
    return dcg / idcg


def recall_at_k(run_scores: Mapping[str, float], qrels: Mapping[str, int], k: int = 100) -> float:
    """Fraction of judged-relevant documents present in the top ``k``."""
    relevant = {doc for doc, rel in qrels.items() if rel > 0}
    if not relevant:
        return 0.0
    hits = relevant & set(_ranked(run_scores, k))
    return len(hits) / len(relevant)


def precision_at_k(run_scores: Mapping[str, float], qrels: Mapping[str, int], k: int = 10) -> float:
    """Fraction of the top ``k`` results that are judged relevant."""
    if k <= 0:
        return 0.0
    relevant = {doc for doc, rel in qrels.items() if rel > 0}
    top = _ranked(run_scores, k)
    return sum(1 for doc in top if doc in relevant) / k


def mrr_at_k(run_scores: Mapping[str, float], qrels: Mapping[str, int], k: int = 10) -> float:
    """Reciprocal rank of the first relevant document within the top ``k``."""
    for rank, doc_id in enumerate(_ranked(run_scores, k), start=1):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


#: Recall cut-offs reported for every run. Recall@2 and Recall@5 are the
#: standard multi-hop retrieval metrics (two supporting paragraphs per question).
EXTRA_RECALL = (2, 5)

#: Per-query values kept in every result record, for paired significance tests.
PER_QUERY_KEYS = ("nDCG@10", "Recall@2", "Recall@5", "Recall@100", "MRR@10")


def per_query_metrics(
    run: Run,
    qrels: Qrels,
    k_values: Sequence[int] = DEFAULT_K,
) -> dict[str, dict[str, float]]:
    """Every metric for every query that has a judged relevant document.

    A query the retriever returned nothing for scores zero; a query with no
    relevant judgement is left out, as in ``pytrec_eval``.
    """
    out: dict[str, dict[str, float]] = {}
    for qid, qrel in qrels.items():
        if not any(rel > 0 for rel in qrel.values()):
            continue
        scores = run.get(qid, {})
        row: dict[str, float] = {}
        for k in k_values:
            row[f"nDCG@{k}"] = ndcg_at_k(scores, qrel, k)
            row[f"Recall@{k}"] = recall_at_k(scores, qrel, k)
            row[f"MRR@{k}"] = mrr_at_k(scores, qrel, k)
        for k in EXTRA_RECALL:
            row.setdefault(f"Recall@{k}", recall_at_k(scores, qrel, k))
        row["P@10"] = precision_at_k(scores, qrel, 10)
        out[qid] = row
    return out


def evaluate(
    run: Run,
    qrels: Qrels,
    k_values: Sequence[int] = DEFAULT_K,
) -> dict[str, float]:
    """Mean metric values over all queries that have judged relevant documents.

    ``run[qid][doc_id] = score`` and ``qrels[qid][doc_id] = relevance``.
    """
    rows = list(per_query_metrics(run, qrels, k_values).values())
    if not rows:
        return {"queries": 0}
    metrics: dict[str, float] = {}
    for key in rows[0]:
        metrics[key] = sum(row[key] for row in rows) / len(rows)
    metrics["queries"] = float(len(rows))
    return {key: (round(value, 4) if key != "queries" else value) for key, value in metrics.items()}


def compact_per_query(
    per_query: Mapping[str, Mapping[str, float]],
    keys: Sequence[str] = PER_QUERY_KEYS,
) -> dict[str, list[float]]:
    """Per-query values as ``{metric: [value per query]}`` plus the query ids.

    Rounded to six places so a record for a thousand queries stays small.
    """
    qids = sorted(per_query)
    out: dict[str, list[Any]] = {"qids": qids}
    for key in keys:
        out[key] = [round(float(per_query[q].get(key, 0.0)), 6) for q in qids]
    return out


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile (``pct`` in 0..100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(ordered[low])
    return float(ordered[low] + (ordered[high] - ordered[low]) * (pos - low))


def latency_stats(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Mean, median, p95, p99 and throughput for per-query latencies."""
    if not latencies_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "qps": 0.0}
    total_ms = sum(latencies_ms)
    return {
        "mean_ms": round(total_ms / len(latencies_ms), 3),
        "p50_ms": round(percentile(latencies_ms, 50), 3),
        "p95_ms": round(percentile(latencies_ms, 95), 3),
        "p99_ms": round(percentile(latencies_ms, 99), 3),
        "qps": round(1000.0 * len(latencies_ms) / total_ms, 2) if total_ms > 0 else 0.0,
    }


def rundown(run: Run, top_k: int = 10) -> dict[str, dict[str, float]]:
    """Trim a run to the top ``k`` documents per query (for smaller result files)."""
    return {
        qid: dict(sorted(scores.items(), key=lambda kv: -kv[1])[:top_k])
        for qid, scores in run.items()
    }


def to_trec(run: Run, tag: str, top_k: int = 100) -> str:
    """Serialise a run in TREC format for external evaluators (``trec_eval``)."""
    lines: list[str] = []
    for qid, scores in run.items():
        ordered = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
        for rank, (doc_id, score) in enumerate(ordered, start=1):
            lines.append(f"{qid} Q0 {doc_id} {rank} {score:.6f} {tag}")
    return "\n".join(lines) + ("\n" if lines else "")


def summarise_rows(rows: Iterable[Mapping[str, Any]], keys: Sequence[str]) -> str:
    """Render a markdown table from mapping rows (used by the docs generator)."""
    header = "| " + " | ".join(keys) + " |"
    sep = "|" + "|".join("---" for _ in keys) + "|"
    body = ["| " + " | ".join(str(row.get(key, "")) for key in keys) + " |" for row in rows]
    return "\n".join([header, sep, *body])
