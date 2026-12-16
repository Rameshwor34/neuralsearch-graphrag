"""Held-out study of tuned and query-adaptive fusion weights.

    python benchmarks/fusion_study.py --datasets scifact,fiqa

Searches BM25 and the dense retriever once per query, then replays RRF and
score (convex-combination) fusion at eleven dense weights from the saved
rankings. Five-fold cross-validation compares the equal weight of plain
hybrid, one weight tuned per dataset, a weight chosen per query by a ridge
model, and the per-query oracle; paired randomisation tests (Holm-corrected)
compare each against plain RRF. Writes ``results/<dataset>/fusion_study.json``.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neuralsearch.bench.pipeline import BenchmarkRunner  # noqa: E402
from neuralsearch.config import RESULTS_DIR, git_dirty, git_sha, hardware_info, write_json  # noqa: E402
from neuralsearch.eval.fusion_study import build_table, cross_validate, summary  # noqa: E402
from neuralsearch.eval.significance import compare, holm  # noqa: E402

SYSTEMS = ("tuned", "adaptive", "dense-only", "oracle")


def study(args: argparse.Namespace, name: str) -> dict[str, Any]:
    print(f"\n=== {name} ===")
    runner = BenchmarkRunner(name, limit_queries=args.limit_queries)
    bm25, dense = runner.bm25(), runner.dense()
    queries = {qid: runner.dataset.queries[qid] for qid in runner.query_ids}
    lexical = {qid: bm25.search(text, k=100) for qid, text in queries.items()}
    dense_runs = {qid: dense.search(text, k=100) for qid, text in queries.items()}
    out: dict[str, Any] = {"dataset": name, "queries": len(queries), "studies": {}}
    for method in ("rrf", "cc"):
        for metric in args.metrics:
            table = build_table(queries, lexical, dense_runs, runner.qrels, method, metric)
            result = cross_validate(table, k=args.folds, l2=args.l2)
            base = result["per_query"]["equal"]
            comparisons = [
                compare(f"{method}-equal", f"{method}-{s}", base, result["per_query"][s], metric)
                for s in SYSTEMS
            ]
            # The question that matters on FiQA: does weighted fusion beat dense alone?
            dense_only = result["per_query"]["dense-only"]
            comparisons += [
                compare("dense-only", f"{method}-{s}", dense_only, result["per_query"][s], metric)
                for s in ("tuned", "adaptive")
            ]
            adjusted = holm([c.p_value for c in comparisons])
            tests = []
            for c, p in zip(comparisons, adjusted, strict=True):
                row = c.as_dict()
                row["p_holm"] = round(p, 6)
                tests.append(row)
            key = f"{method}/{metric}"
            out["studies"][key] = {**summary(result), "significance": tests}
            means = result["means"]
            print(
                f"  {key:<16} equal {means['equal']:.4f}  tuned {means['tuned']:.4f}  "
                f"adaptive {means['adaptive']:.4f}  dense {means['dense-only']:.4f}  "
                f"oracle {means['oracle']:.4f}  alphas {result['tuned_alphas']}"
            )
            for row in tests:
                print(
                    f"    {row['system']:<14} vs {row['baseline']:<10} "
                    f"delta {row['delta']:+.4f} [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] "
                    f"p_holm {row['p_holm']:.4f} w/l/t {row['wins']}/{row['losses']}/{row['ties']}"
                )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="scifact,fiqa")
    parser.add_argument("--metrics", default="nDCG@10")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--l2", type=float, default=10.0)
    parser.add_argument("--limit-queries", type=int, default=None)
    args = parser.parse_args(argv)
    args.metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    provenance = {
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware_info(),
        "command": " ".join(sys.argv),
        "seed": 42,
    }
    for name in [n.strip() for n in args.datasets.split(",") if n.strip()]:
        payload = study(args, name)
        payload["provenance"] = provenance
        write_json(RESULTS_DIR / name / "fusion_study.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
