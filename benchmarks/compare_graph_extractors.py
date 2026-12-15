"""Compare entity extractors on one dataset's graph retrieval.

    python benchmarks/compare_graph_extractors.py --dataset scifact

Builds one graph per extractor backend (``regex``, ``blank`` and the spaCy
model), evaluates the same hybrid-plus-PPR retriever on each, and records
entity counts, edges, build time and retrieval metrics in
``results/<dataset>/graph_extractor_comparison.json``.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neuralsearch.bench.pipeline import BenchmarkRunner  # noqa: E402
from neuralsearch.config import (  # noqa: E402
    RESULTS_DIR,
    git_dirty,
    git_sha,
    hardware_info,
    write_json,
)
from neuralsearch.retrieval import evaluate_retriever  # noqa: E402


class _QueryView:
    """Dataset view restricted to the runner's selected query ids."""

    def __init__(self, runner: BenchmarkRunner) -> None:
        self.name = runner.dataset.name
        self.queries = {qid: runner.dataset.queries[qid] for qid in runner.query_ids}
        self.qrels = runner.qrels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument(
        "--extractors",
        nargs="+",
        default=["regex", "blank", "spacy"],
        choices=["auto", "spacy", "blank", "regex"],
    )
    parser.add_argument("--model", default="en_core_web_sm")
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--limit-queries", type=int, default=None)
    args = parser.parse_args(argv)

    runner = BenchmarkRunner(
        args.dataset,
        limit_queries=args.limit_queries,
        graph_extractor=args.extractors[0],
        graph_model=args.model,
    )
    print(f"{len(runner.doc_ids)} documents, {len(runner.query_ids)} queries")
    base = runner.hybrid()
    view = _QueryView(runner)

    rows: list[dict[str, Any]] = []
    for backend in args.extractors:
        graph = runner.graph(
            base,
            hops=args.hops,
            extractor=backend,
            model=args.model,
            label=f"graph-hybrid-ppr-{backend}",
        )
        started = time.perf_counter()
        outcome = evaluate_retriever(
            graph,
            view,
            config=f"graph-hybrid-ppr-{backend}",
            top_k=100,
            progress=True,
        )
        evaluation_time_s = time.perf_counter() - started
        record = outcome.record(runner.qrels, seed=runner.seed, notes=f"extractor={backend}")
        graph_stats = graph.stats()["graph"]
        row = {
            "requested_extractor": backend,
            "extractor": graph_stats["extractor"],
            "passages": graph_stats["passages"],
            "entities": graph_stats["entities"],
            "edges": graph_stats["edges"],
            "avg_degree": graph_stats["avg_degree"],
            "dropped_entities": graph_stats["dropped_entities"],
            "build_time_s": graph_stats["build_time_s"],
            "evaluation_time_s": round(evaluation_time_s, 2),
            "metrics": record["metrics"],
            "latency": record["latency"],
        }
        rows.append(row)
        print(
            f"  {backend:<6} loaded={row['extractor']['extractor']:<11} "
            f"entities={row['entities']:>6} edges={row['edges']:>6} "
            f"nDCG@10={record['metrics'].get('nDCG@10', 0):.4f} "
            f"R@100={record['metrics'].get('Recall@100', 0):.4f} "
            f"p95={record['latency']['p95_ms']:.1f}ms"
        )

    payload = {
        "dataset": args.dataset,
        "hops": args.hops,
        "model": args.model,
        "documents": len(runner.doc_ids),
        "queries": len(runner.query_ids),
        "rows": rows,
        "provenance": {
            "git_sha": git_sha(),
            "git_dirty": git_dirty(),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hardware": hardware_info(),
            "command": " ".join(sys.argv),
            "seed": runner.seed,
        },
    }
    out = RESULTS_DIR / args.dataset / "graph_extractor_comparison.json"
    write_json(out, payload)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
