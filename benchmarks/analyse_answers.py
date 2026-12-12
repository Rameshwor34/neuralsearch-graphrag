"""Re-analyse the answer layer: dev/test split, bootstrap CIs, refusal causes.

    python benchmarks/analyse_answers.py --dataset scifact --queries 300

The answer writer and the coverage threshold are frozen (top-passage writer,
``min_coverage=0.5``, ``max_passages=6``). This script does not tune anything. It
re-measures the frozen system and answers four questions that a single mean
cannot:

1. How stable is the number? A 95 % bootstrap CI over queries, on a held-out
   half of the queries.
2. Is the writer change real? A paired bootstrap of the current rule against the
   previous rule (highest-overlap sentences over all passages) on the same
   queries.
3. Why did a query get refused? A refusal is only a threshold decision if a
   judged-relevant document actually reached the numbered evidence.
4. Why is a relevant document missing at all? Retrieval miss (not in the top k)
   or ranking miss (retrieved but dropped from the evidence window).

Results go to ``results/<dataset>/answer_eval_split.json``. Nothing here changes
the default system; the old rule lives in this file only so the comparison can be
re-run.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neuralsearch.bench.pipeline import BenchmarkRunner  # noqa: E402
from neuralsearch.config import RESULTS_DIR, git_dirty, git_sha, hardware_info, write_json  # noqa: E402
from neuralsearch.rag.answer import (  # noqa: E402
    _MARKER_RE,
    Evidence,
    _scored_sentences,
    build_evidence,
    content_terms,
    evidence_coverage,
    extractive_answer,
)
from neuralsearch.retrieval import Retriever  # noqa: E402

BOOTSTRAP_RESAMPLES = 2000
SPLIT_SEED = 42


def legacy_spread_answer(query: str, evidence: Sequence[Evidence]) -> str:
    """The writer that was replaced in 87646be: best-overlap sentences anywhere.

    Copied from the pre-change source on purpose. It is the baseline for the
    paired comparison and is not used by the service.
    """
    terms = content_terms(query)
    if not terms:
        return ""
    candidates: list[tuple[float, int, int, str, int]] = []
    for item in evidence:
        for overlap, position, sentence in _scored_sentences(terms, item.text):
            candidates.append((overlap, item.marker, position, sentence, item.rank))
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    if not candidates or candidates[0][0] <= 0.0:
        return ""
    floor = candidates[0][0] * 0.5
    chosen = [c for c in candidates if c[0] >= floor][:3]
    chosen.sort(key=lambda c: (c[1], c[2]))
    return " ".join(f"{sentence} [{marker}]" for _, marker, _, sentence, _ in chosen)


def prefix_coverage(query: str, evidence: Sequence[Evidence], width: int = 6) -> float:
    """Coverage with a six-character prefix match, to size the word-form gap.

    The real matcher compares whole words, so "reduces" does not match "reduce".
    A prefix match is a loose proxy for light stemming and an upper bound on how
    much of the refusal rate that gap can explain. It is measured here and not
    used by the service: the threshold stays frozen.
    """
    terms = {w[:width] for w in content_terms(query)}
    if not terms:
        return 1.0
    found: set[str] = set()
    for item in evidence:
        found |= {w[:width] for w in content_terms(item.text)}
    return len(terms & found) / len(terms)


def cited_precision(text: str, evidence: Sequence[Evidence], relevant: set[str]) -> float:
    """Share of cited passages whose doc_id the judges marked relevant."""
    markers = {int(m) for m in _MARKER_RE.findall(text)}
    cited = [item.doc_id for item in evidence if item.marker in markers and item.doc_id]
    if not cited:
        return 0.0
    return sum(1 for doc_id in cited if doc_id in relevant) / len(cited)


def bootstrap_mean(values: Sequence[float], seed: int = SPLIT_SEED) -> dict[str, float]:
    """95 % percentile bootstrap CI of the mean."""
    if not values:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        statistics.fmean(values[rng.randrange(n)] for _ in range(n))
        for _ in range(BOOTSTRAP_RESAMPLES)
    )
    low = means[int(0.025 * BOOTSTRAP_RESAMPLES)]
    high = means[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]
    return {
        "mean": round(statistics.fmean(values), 4),
        "low": round(low, 4),
        "high": round(high, 4),
    }


def bootstrap_paired(diffs: Sequence[float], seed: int = SPLIT_SEED) -> dict[str, float]:
    """95 % CI of the mean paired difference (same resampled queries for both)."""
    out = bootstrap_mean(diffs, seed=seed)
    out["wins"] = sum(1 for d in diffs if d > 0)
    out["losses"] = sum(1 for d in diffs if d < 0)
    out["ties"] = sum(1 for d in diffs if d == 0)
    return out


def summarise_split(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    answered = [row for row in rows if not row["refused"]]
    cited = [row for row in answered if row["citations"] > 0]
    return {
        "queries": len(rows),
        "answered": len(answered),
        "refused": len(rows) - len(answered),
        "refusal_rate": bootstrap_mean([float(row["refused"]) for row in rows]),
        "citation_precision_answered": bootstrap_mean([row["precision"] for row in cited]),
        "citation_precision_all_queries": bootstrap_mean(
            [
                row["precision"] if row["citations"] > 0 and not row["refused"] else 0.0
                for row in rows
            ]
        ),
        "gold_in_evidence_rate": bootstrap_mean([float(row["gold_in_evidence"]) for row in rows]),
        "coverage": bootstrap_mean([row["coverage"] for row in rows]),
        "latency_ms": {
            "p50": round(statistics.median([row["latency_ms"] for row in rows]), 3),
            "p95": round(sorted(row["latency_ms"] for row in rows)[int(0.95 * len(rows)) - 1], 3),
        },
    }


def classify(row: dict[str, Any]) -> str:
    """Name the first place a relevant document was lost."""
    if not row["relevant_docs"]:
        return "no_qrels"
    if not row["gold_in_hits"]:
        return "retrieval_miss"
    if not row["gold_in_evidence"]:
        return "ranking_miss"
    return "threshold_error"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--mode", default="hybrid")
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--min-coverage", type=float, default=0.5)
    parser.add_argument("--max-passages", type=int, default=6)
    parser.add_argument("--max-chars", type=int, default=6000)
    args = parser.parse_args(argv)

    runner = BenchmarkRunner(args.dataset)
    retrievers = {"bm25": runner.bm25(), "hybrid": runner.hybrid(), "dense": runner.dense()}
    retriever = cast(Retriever, retrievers[args.mode])
    texts = runner.text_by_id

    query_ids = list(runner.query_ids[: args.queries])
    # Fixed shuffle, then half dev / half test. Nothing is tuned on dev, so the
    # split measures stability, not generalisation of a fitted parameter.
    shuffled = list(query_ids)
    random.Random(SPLIT_SEED).shuffle(shuffled)
    half = len(shuffled) // 2
    split_of = {qid: "dev" for qid in shuffled[:half]}
    split_of.update({qid: "test" for qid in shuffled[half:]})

    rows: list[dict[str, Any]] = []
    for qid in query_ids:
        started = time.perf_counter()
        query = runner.dataset.queries[qid]
        hits = retriever.search(query, k=max(args.k, args.max_passages))
        evidence = build_evidence(
            hits, texts, max_passages=args.max_passages, max_chars=args.max_chars
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        relevant = {doc_id for doc_id, grade in runner.qrels[qid].items() if grade > 0}
        coverage = evidence_coverage(query, evidence)
        loose_coverage = prefix_coverage(query, evidence)
        refused = not evidence or coverage < args.min_coverage
        current = extractive_answer(query, evidence)
        legacy = legacy_spread_answer(query, evidence)
        current_markers = {int(m) for m in _MARKER_RE.findall(current)}
        row = {
            "qid": qid,
            "split": split_of[qid],
            "question": query,
            "refused": refused,
            "coverage": round(coverage, 4),
            "coverage_prefix": round(loose_coverage, 4),
            "relevant_docs": len(relevant),
            "gold_in_hits": bool(relevant & {doc_id for doc_id, _ in hits}),
            "gold_in_evidence": bool(relevant & {item.doc_id for item in evidence}),
            "evidence": len(evidence),
            "citations": len(current_markers) if not refused else 0,
            "precision": cited_precision(current, evidence, relevant)
            if not refused and current_markers
            else 0.0,
            "precision_legacy": (
                cited_precision(legacy, evidence, relevant)
                if not refused and _MARKER_RE.findall(legacy)
                else 0.0
            ),
            "latency_ms": round(latency_ms, 3),
        }
        if refused:
            row["cause"] = classify(row)
        elif not row["gold_in_evidence"]:
            row["cause"] = classify(row)
        rows.append(row)

    splits = {
        name: summarise_split([row for row in rows if row["split"] == name])
        for name in ("dev", "test")
    }
    all_rows = summarise_split(rows)
    for summary in splits.values():
        del summary["latency_ms"]
    del all_rows["latency_ms"]

    paired = {}
    for name, subset in (
        ("dev", [r for r in rows if r["split"] == "dev"]),
        ("test", [r for r in rows if r["split"] == "test"]),
        ("all", rows),
    ):
        paired[name] = bootstrap_paired([r["precision"] - r["precision_legacy"] for r in subset])

    refusals = [row for row in rows if row["refused"]]
    missing = [row for row in rows if not row["refused"] and not row["gold_in_evidence"]]

    def _counts(subset: Sequence[dict[str, Any]]) -> dict[str, int]:
        out: dict[str, int] = {}
        for row in subset:
            out[row["cause"]] = out.get(row["cause"], 0) + 1
        return out

    # Refusals that the word-form gap alone would have avoided: the evidence does
    # share the query's words, just in another inflection.
    loose_pass = [row for row in refusals if row["coverage_prefix"] >= args.min_coverage]

    record = {
        "dataset": args.dataset,
        "mode": args.mode,
        "frozen": {
            "writer": "top-ranked passage",
            "min_coverage": args.min_coverage,
            "max_passages": args.max_passages,
            "max_chars": args.max_chars,
            "k": args.k,
        },
        "split": {
            "seed": SPLIT_SEED,
            "method": "shuffle query ids with random.Random(seed); first half dev, rest test",
            "dev": len([r for r in rows if r["split"] == "dev"]),
            "test": len([r for r in rows if r["split"] == "test"]),
        },
        "summary": {"dev": splits["dev"], "test": splits["test"], "all": all_rows},
        "paired_writer_comparison": {
            "definition": (
                "per-query citation precision with a refused or uncited answer counted as 0, "
                "bootstrap over the same queries for both rules (current minus legacy spread rule)"
            ),
            **paired,
        },
        "refusal_and_miss_causes": {
            "refusals": len(refusals),
            "refusals_by_cause": _counts(refusals),
            "answered_without_relevant_evidence": len(missing),
            "misses_by_cause": _counts(missing),
            "word_form_gap": {
                "definition": (
                    "refusals whose six-character prefix coverage reaches the threshold, "
                    "so only the suffix of a word prevented the answer"
                ),
                "refusals_that_would_pass": len(loose_pass),
                "share_of_refusals": round(len(loose_pass) / max(len(refusals), 1), 4),
                "mean_coverage": round(
                    statistics.fmean(row["coverage"] for row in rows), 4
                ),
                "mean_prefix_coverage": round(
                    statistics.fmean(row["coverage_prefix"] for row in rows), 4
                ),
            },
            "definitions": {
                "retrieval_miss": "no judged-relevant document in the top k hits",
                "ranking_miss": (
                    "a relevant document was retrieved but dropped from the evidence window"
                ),
                "threshold_error": (
                    "a relevant document was in the evidence, but coverage fell below the threshold"
                ),
                "no_qrels": "the query has no judged-relevant document",
            },
        },
        "rows": rows,
        "provenance": {
            "git_sha": git_sha(),
            "git_dirty": git_dirty(),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hardware": hardware_info(),
            "command": " ".join(sys.argv),
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
    }
    out = RESULTS_DIR / args.dataset / "answer_eval_split.json"
    write_json(out, record)

    for name in ("dev", "test", "all"):
        s = record["summary"][name]
        prec = s["citation_precision_answered"]
        print(
            f"{name:4s} n={s['queries']:3d} refused={s['refused']:2d} "
            f"precision(answered)={prec['mean']:.3f} [{prec['low']:.3f},{prec['high']:.3f}] "
            f"precision(all)={s['citation_precision_all_queries']['mean']:.3f} "
            f"gold_in_evidence={s['gold_in_evidence_rate']['mean']:.3f}"
        )
    for name, stats in paired.items():
        print(
            f"paired {name:4s} delta={stats['mean']:+.3f} "
            f"[{stats['low']:+.3f},{stats['high']:+.3f}] "
            f"w/l/t={stats['wins']}/{stats['losses']}/{stats['ties']}"
        )
    print("refusals by cause", record["refusal_and_miss_causes"]["refusals_by_cause"])
    print("misses by cause", record["refusal_and_miss_causes"]["misses_by_cause"])
    print(
        "word-form gap: refusals that would pass on prefix match",
        record["refusal_and_miss_causes"]["word_form_gap"]["refusals_that_would_pass"],
        "of",
        len(refusals),
    )
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
