"""Evaluate the cited-answer layer against BEIR relevance judgments.

    python benchmarks/evaluate_answers.py --dataset scifact --queries 100

Metrics and their limits are explained in ``neuralsearch.rag.evaluate``. The
record lands in ``results/<dataset>/answer_eval.json`` with the usual provenance:
git SHA, seed, timestamp and hardware.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neuralsearch.bench.pipeline import BenchmarkRunner  # noqa: E402
from neuralsearch.config import RESULTS_DIR, git_dirty, git_sha, hardware_info, write_json  # noqa: E402
from neuralsearch.rag.answer import Answerer  # noqa: E402
from neuralsearch.rag.evaluate import score_answer, summarise  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--mode", default="hybrid", help="retriever the answerer uses")
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--min-coverage", type=float, default=0.5)
    args = parser.parse_args(argv)

    if args.mode not in {"bm25", "dense", "hybrid", "graph"}:
        parser.error(f"unknown mode {args.mode!r}")

    runner = BenchmarkRunner(args.dataset)
    retrievers = {"bm25": runner.bm25(), "hybrid": runner.hybrid(), "dense": runner.dense()}
    if args.mode == "graph":
        retrievers["graph"] = runner.graph(retrievers["hybrid"])
    answerer = Answerer(
        retrievers, runner.text_by_id, max_passages=6, min_coverage=args.min_coverage
    )

    query_ids = runner.query_ids[: args.queries]
    rows = []
    for qid in query_ids:
        answer = answerer.answer(runner.dataset.queries[qid], mode=args.mode, k=args.k)
        gold = runner.dataset.answers.get(qid)
        rows.append(score_answer(answer, runner.qrels[qid], gold))

    summary = summarise(rows)
    record = {
        "dataset": args.dataset,
        "mode": args.mode,
        "requests": {
            "queries": len(query_ids),
            "k": args.k,
            "min_coverage": args.min_coverage,
            "max_passages": answerer.max_passages,
        },
        "summary": summary,
        "rows": rows,
        "provenance": {
            "git_sha": git_sha(),
            "git_dirty": git_dirty(),
            "seed": 42,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hardware": hardware_info(),
            "command": " ".join(sys.argv),
        },
        "notes": (
            "BEIR qrels stand in for reference answers: cited_precision asks whether a "
            "cited document is judged relevant, not whether the prose is correct."
        ),
    }
    out = RESULTS_DIR / args.dataset / "answer_eval.json"
    write_json(out, record)
    print(f"{summary}")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
