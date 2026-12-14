"""Measure light stemming for coverage without changing the frozen system.

    python benchmarks/evaluate_stemming.py --dataset scifact --queries 300

Coverage compares whole words, so "reduces" does not match "reduce"; 17 of 36
SciFact refusals would pass a six-character prefix match (docs/EVALUATION.md
section 8). This script replays the same queries and evidence, computes coverage
with the Snowball English stemmer, and reports what would change if the matcher
used stems. It does not modify ``content_terms`` or the service.

The existing dev/test split from ``answer_eval_split.json`` is reused by qid.
The stemmer is a standard, fixed choice, so the test half is not used to tune
anything; it is reported separately as the held-out check.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

import snowballstemmer  # noqa: E402
from analyse_answers import (  # noqa: E402
    bootstrap_mean,
    bootstrap_paired,
    cited_precision,
    prefix_coverage,
)

from neuralsearch.bench.pipeline import BenchmarkRunner  # noqa: E402
from neuralsearch.config import (  # noqa: E402
    RESULTS_DIR,
    git_dirty,
    git_sha,
    hardware_info,
    write_json,
)
from neuralsearch.rag.answer import (  # noqa: E402
    _MARKER_RE,
    Evidence,
    build_evidence,
    content_terms,
    evidence_coverage,
    extractive_answer,
)
from neuralsearch.retrieval import Retriever  # noqa: E402


def stem_coverage(query: str, evidence: Sequence[Evidence], stemmer: Any) -> float:
    """Coverage after reducing every content term to its Snowball stem."""
    terms = {stemmer.stemWord(word) for word in content_terms(query)}
    if not terms:
        return 1.0
    found: set[str] = set()
    for item in evidence:
        found |= {stemmer.stemWord(word) for word in content_terms(item.text)}
    return len(terms & found) / len(terms)


def summarise(rows: Sequence[dict[str, Any]], variant: str) -> dict[str, Any]:
    answered = [row for row in rows if not row[f"refused_{variant}"]]
    cited = [row for row in answered if row["citations"] > 0]
    return {
        "queries": len(rows),
        "answered": len(answered),
        "refused": len(rows) - len(answered),
        "refusal_rate": bootstrap_mean([float(row[f"refused_{variant}"]) for row in rows]),
        "citation_precision_answered": bootstrap_mean([row["precision"] for row in cited]),
        "citation_precision_all_queries": bootstrap_mean(
            [
                row["precision"] if row["citations"] > 0 and not row[f"refused_{variant}"] else 0.0
                for row in rows
            ]
        ),
        "gold_in_evidence_rate": bootstrap_mean([float(row["gold_in_evidence"]) for row in rows]),
        "coverage": bootstrap_mean([row[f"coverage_{variant}"] for row in rows]),
    }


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

    frozen_path = RESULTS_DIR / args.dataset / "answer_eval_split.json"
    if not frozen_path.exists():
        print(f"missing {frozen_path}; run benchmarks/analyse_answers.py first", file=sys.stderr)
        return 1
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    split_of = {row["qid"]: row["split"] for row in frozen["rows"]}

    runner = BenchmarkRunner(args.dataset)
    retrievers = {"bm25": runner.bm25(), "hybrid": runner.hybrid(), "dense": runner.dense()}
    retriever = cast(Retriever, retrievers[args.mode])
    texts = runner.text_by_id
    stemmer = snowballstemmer.stemmer("english")

    query_ids = list(runner.query_ids[: args.queries])
    missing = [qid for qid in query_ids if qid not in split_of]
    if missing:
        print(f"split assignment missing for {len(missing)} query ids", file=sys.stderr)
        return 1

    rows: list[dict[str, Any]] = []
    for qid in query_ids:
        query = runner.dataset.queries[qid]
        hits = retriever.search(query, k=max(args.k, args.max_passages))
        evidence = build_evidence(
            hits, texts, max_passages=args.max_passages, max_chars=args.max_chars
        )
        relevant = {doc_id for doc_id, grade in runner.qrels[qid].items() if grade > 0}

        coverage_exact = evidence_coverage(query, evidence)
        coverage_stem = stem_coverage(query, evidence, stemmer)
        answer = extractive_answer(query, evidence)
        markers = {int(m) for m in _MARKER_RE.findall(answer)}
        precision = cited_precision(answer, evidence, relevant) if markers else 0.0
        rows.append(
            {
                "qid": qid,
                "split": split_of[qid],
                "question": query,
                "coverage_exact": round(coverage_exact, 4),
                "coverage_stem": round(coverage_stem, 4),
                "coverage_prefix": round(prefix_coverage(query, evidence), 4),
                "refused_exact": (not evidence or coverage_exact < args.min_coverage),
                "refused_stem": (not evidence or coverage_stem < args.min_coverage),
                "gold_in_evidence": bool(relevant & {item.doc_id for item in evidence}),
                "citations": len(markers),
                "precision": precision,
            }
        )

    summaries = {
        variant: {
            name: summarise(
                [row for row in rows if name == "all" or row["split"] == name], variant
            )
            for name in ("dev", "test", "all")
        }
        for variant in ("exact", "stem")
    }
    flipped = [row for row in rows if row["refused_exact"] and not row["refused_stem"]]
    regressed = [row for row in rows if not row["refused_exact"] and row["refused_stem"]]
    paired = {
        name: bootstrap_paired(
            [
                (
                    row["precision"] if not row["refused_stem"] and row["citations"] > 0 else 0.0
                )
                - (row["precision"] if not row["refused_exact"] and row["citations"] > 0 else 0.0)
                for row in rows
                if name == "all" or row["split"] == name
            ]
        )
        for name in ("dev", "test", "all")
    }
    coverage_delta = {}
    for name in ("dev", "test", "all"):
        subset = [row for row in rows if name == "all" or row["split"] == name]
        total = sum(row["coverage_stem"] - row["coverage_exact"] for row in subset)
        coverage_delta[name] = round(total / max(len(subset), 1), 4)

    record = {
        "dataset": args.dataset,
        "mode": args.mode,
        "frozen": {
            "writer": "top-ranked passage (unchanged)",
            "min_coverage": args.min_coverage,
            "max_passages": args.max_passages,
            "max_chars": args.max_chars,
            "k": args.k,
        },
        "split": frozen["split"],
        "matcher": {
            "name": "Snowball English stemmer",
            "module": "snowballstemmer",
            "applied_to": "content_terms on both sides of evidence_coverage",
        },
        "summary": summaries,
        "matched_refusals": {
            "refusals_that_would_be_answered": len(flipped),
            "share_of_refusals": round(
                len(flipped) / max(sum(1 for row in rows if row["refused_exact"]), 1), 4
            ),
            "answered_that_would_be_refused": len(regressed),
            "mean_coverage_delta": coverage_delta,
            "flipped": [
                {
                    "qid": row["qid"],
                    "split": row["split"],
                    "question": row["question"],
                    "coverage_exact": row["coverage_exact"],
                    "coverage_stem": row["coverage_stem"],
                    "precision": row["precision"],
                }
                for row in flipped
            ],
        },
        "paired_precision_delta": {
            "definition": (
                "per-query citation precision with a refused or uncited answer counted as 0, "
                "bootstrap over the same queries (stem minus exact)"
            ),
            **paired,
        },
        "rows": rows,
        "provenance": {
            "git_sha": git_sha(),
            "git_dirty": git_dirty(),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hardware": hardware_info(),
            "command": " ".join(sys.argv),
            "bootstrap_resamples": 2000,
        },
    }
    out = RESULTS_DIR / args.dataset / "coverage_stemming.json"
    write_json(out, record)

    for name in ("dev", "test", "all"):
        exact = summaries["exact"][name]
        stem = summaries["stem"][name]
        delta = paired[name]
        print(
            f"{name:4s} n={exact['queries']:3d} refused exact/stem="
            f"{exact['refused']:2d}/{stem['refused']:2d} "
            f"precision(answered) exact/stem="
            f"{exact['citation_precision_answered']['mean']:.3f}/"
            f"{stem['citation_precision_answered']['mean']:.3f} "
            f"delta={delta['mean']:+.3f} [{delta['low']:+.3f},{delta['high']:+.3f}]"
        )
    print(
        "refusals that stemming would answer",
        len(flipped),
        "of",
        sum(1 for row in rows if row["refused_exact"]),
        f"(mean coverage +{coverage_delta['all']:.3f})",
    )
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
