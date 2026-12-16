"""Held-out study of routing between hybrid retrieval and graph expansion.

    python benchmarks/router_study.py --datasets hotpotqa-1k,2wiki-1k,musique-1k

For every query of every dataset this runs hybrid and graph retrieval once
(interleaved, so machine drift hits both), records their per-query metric and
latency, and computes the routing features from the hybrid seeds. Then:

* 5-fold cross-validation of every policy: the fixed margin rule (0.02), the
  margin rule with its threshold tuned on the training folds, a logistic router
  on query-text features (the Adaptive-RAG family) and one on retrieval-time
  features. Thresholds and weights never see the fold they are scored on.
* budget curves: the metric each policy reaches when it may send a given share
  of queries to the graph, and the latency that share costs;
* paired randomisation tests (Holm-corrected) of each policy against always-
  hybrid, on the out-of-fold decisions;
* transfer: train on one dataset, route another.

Writes ``results/<dataset>/router_study.json``, a router trained on all of that
dataset's queries in ``results/<dataset>/router_model.json``, and
``results/router_transfer.json``.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "benchmarks"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from evaluate_routing import _run_modes_interleaved  # noqa: E402

from neuralsearch.bench.pipeline import BenchmarkRunner  # noqa: E402
from neuralsearch.config import RESULTS_DIR, git_dirty, git_sha, hardware_info, write_json  # noqa: E402
from neuralsearch.eval.metrics import per_query_metrics  # noqa: E402
from neuralsearch.eval.routing_study import (  # noqa: E402
    QueryRow,
    cross_validate,
    per_query_metric,
    transfer,
)
from neuralsearch.eval.significance import compare, holm  # noqa: E402
from neuralsearch.hybrid.learned_router import (  # noqa: E402
    ALL_FEATURES,
    LogisticRouter,
    routing_features,
)

POLICIES = ("margin-fixed", "margin-tuned", "learned-query-only", "learned-retrieval")


def collect(args: argparse.Namespace, name: str) -> dict[str, list[QueryRow]]:
    """Per-query rows for each metric studied."""
    print(f"\n=== {name} ===")
    runner = BenchmarkRunner(
        name,
        limit_queries=args.limit_queries,
        graph_extractor=args.graph_extractor,
        graph_model=args.graph_model,
    )
    hybrid = runner.hybrid()
    graph = runner.graph(
        runner.hybrid(), hops=args.hops, label="graph-hybrid-ppr", title_links=args.title_links
    )
    queries = {qid: runner.dataset.queries[qid] for qid in runner.query_ids}
    print(f"{len(runner.doc_ids)} documents, {len(queries)} queries")
    runs, latencies = _run_modes_interleaved({"hybrid": hybrid, "graph": graph}, queries, top_k=100)
    per_h = per_query_metrics(runs["hybrid"], runner.qrels)
    per_g = per_query_metrics(runs["graph"], runner.qrels)
    graph_obj = graph.graph_obj
    rows: dict[str, list[QueryRow]] = {metric: [] for metric in args.metrics}
    for index, qid in enumerate(queries):
        if qid not in per_h:
            continue
        seeds = sorted(runs["hybrid"][qid].items(), key=lambda kv: -kv[1])[:30]
        features = routing_features(queries[qid], seeds, graph_obj)
        for metric in args.metrics:
            rows[metric].append(
                QueryRow(
                    qid,
                    features,
                    per_h[qid][metric],
                    per_g[qid][metric],
                    latencies["hybrid"][index],
                    latencies["graph"][index],
                )
            )
    return rows


def significance(rows: list[QueryRow], study: dict[str, Any], metric: str) -> list[dict]:
    base = per_query_metric(rows, set())
    comparisons = [
        compare(
            "always-hybrid",
            policy,
            base,
            per_query_metric(rows, set(study["routes"][policy])),
            metric=metric,
        )
        for policy in POLICIES
    ]
    adjusted = holm([c.p_value for c in comparisons])
    out = []
    for comparison, p_holm in zip(comparisons, adjusted, strict=True):
        row = comparison.as_dict()
        row["p_holm"] = round(p_holm, 6)
        out.append(row)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="hotpotqa-1k,2wiki-1k,musique-1k")
    parser.add_argument("--metrics", default="nDCG@10,Recall@5")
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--l2", type=float, default=1.0)
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument(
        "--graph-extractor", default="blank", choices=["auto", "spacy", "blank", "regex"]
    )
    parser.add_argument("--graph-model", default="en_core_web_sm")
    parser.add_argument(
        "--title-links", action="store_true", help="link every passage to its title entity"
    )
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
    names = [n.strip() for n in args.datasets.split(",") if n.strip()]
    collected = {name: collect(args, name) for name in names}

    for name, by_metric in collected.items():
        payload: dict[str, Any] = {"dataset": name, "metrics": {}, "provenance": provenance}
        for metric, rows in by_metric.items():
            study = cross_validate(rows, k=args.folds, l2=args.l2)
            study["significance_vs_hybrid"] = significance(rows, study, metric)
            study.pop("routes")
            payload["metrics"][metric] = study
            print(f"\n[{name}] {metric}, {len(rows)} queries, out-of-fold:")
            for policy, result in study["policies"].items():
                print(
                    f"  {policy:<20} {result['metric']:.4f}  graph {result['graph_share']:.0%}"
                    f"  {result['mean_ms']:.1f} ms  AUC {result.get('ranking_auc', '-')}"
                )
        primary = by_metric[args.metrics[0]]
        model = LogisticRouter(features=ALL_FEATURES, l2=args.l2).fit(
            [r.features for r in primary],
            [int(r.gain > 0) for r in primary],
            [r.gain for r in primary],
        )
        out_dir = RESULTS_DIR / name
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save(out_dir / "router_model.json")
        write_json(out_dir / "router_study.json", payload)

    pairs: dict[str, Any] = {}
    metric = args.metrics[0]
    for train in names:
        for test in names:
            if train != test:
                pairs[f"{train} -> {test}"] = transfer(
                    collected[train][metric], collected[test][metric], l2=args.l2
                )
    if pairs:
        write_json(
            RESULTS_DIR / "router_transfer.json",
            {"metric": metric, "pairs": pairs, "provenance": provenance},
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
