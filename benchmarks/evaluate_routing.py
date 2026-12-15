"""Evaluate query-type routing between hybrid RRF and graph expansion.

    python benchmarks/evaluate_routing.py --datasets scifact,hotpotqa-mini

Runs hybrid, graph and the relative-margin router on both proxy datasets, with
the three modes interleaved query by query so machine drift hits them equally.
Each mode gets its own retriever (and query-embedding cache), and the router is
measured directly rather than estimated from the other two rows.

Writes ``results/query_routing.json`` with per-query-set metrics, latency,
route counts, threshold sensitivity and feature correlations.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from multihop import supporting_fact_recall  # noqa: E402

from neuralsearch.bench.pipeline import BenchmarkRunner  # noqa: E402
from neuralsearch.config import (  # noqa: E402
    RESULTS_DIR,
    git_dirty,
    git_sha,
    hardware_info,
    write_json,
)
from neuralsearch.eval.metrics import evaluate, latency_stats, ndcg_at_k  # noqa: E402
from neuralsearch.hybrid.router import RouterRetriever, query_features  # noqa: E402


def _relative_margin(scores: dict[str, float]) -> float:
    ordered = sorted(scores.values(), reverse=True)
    if len(ordered) < 2:
        return 1.0
    top1, top2 = ordered[0], ordered[1]
    if abs(top1) <= 1e-12:
        return 0.0
    return max(0.0, (top1 - top2) / abs(top1))


def _run_modes_interleaved(
    retrievers: dict[str, Any],
    queries: dict[str, str],
    top_k: int = 100,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, list[float]]]:
    """Search every query once per mode, rotating mode order to spread drift."""
    names = list(retrievers)
    runs: dict[str, dict[str, dict[str, float]]] = {name: {} for name in names}
    latencies: dict[str, list[float]] = {name: [] for name in names}
    for retriever in retrievers.values():
        retriever.search("warmup query", k=top_k)
    for index, (qid, query) in enumerate(queries.items()):
        shift = index % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            started = time.perf_counter()
            hits = retrievers[name].search(query, k=top_k)
            latencies[name].append((time.perf_counter() - started) * 1000.0)
            runs[name][qid] = {doc_id: float(score) for doc_id, score in hits}
    return runs, latencies


def _correlation(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx, my = statistics.mean(xs), statistics.mean(ys)
    numerator = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=False))
    denominator = math.sqrt(
        sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)
    )
    return numerator / denominator if denominator else 0.0


def _record(
    config: str,
    run: dict[str, dict[str, float]],
    latencies_ms: list[float],
    qrels: dict[str, dict[str, int]],
    graph_routed: int,
) -> dict[str, Any]:
    return {
        "config": config,
        "metrics": evaluate(run, qrels),
        "supporting_fact_recall": {
            f"@{k}": round(supporting_fact_recall(run, qrels, k), 4) for k in (2, 5, 10)
        },
        "latency": latency_stats(latencies_ms),
        "graph_routed": graph_routed,
        "graph_fraction": round(graph_routed / max(len(run), 1), 4),
    }


def evaluate_dataset(
    args: argparse.Namespace,
    name: str,
    thresholds: list[float],
) -> dict[str, Any]:
    print(f"\n=== {name} ===")
    runner = BenchmarkRunner(
        name,
        limit_queries=args.limit_queries,
        graph_extractor=args.graph_extractor,
        graph_model=args.graph_model,
    )
    hybrid = runner.hybrid()
    graph = runner.graph(runner.hybrid(), hops=args.hops, label="graph-hybrid-ppr")
    router_hybrid = runner.hybrid()
    router_graph = runner.graph(router_hybrid, hops=args.hops)
    router = RouterRetriever(
        router_hybrid,
        router_graph,
        margin_threshold=args.margin_threshold,
        label="router-relative-margin",
    )
    queries = {qid: runner.dataset.queries[qid] for qid in runner.query_ids}
    print(f"{len(runner.doc_ids)} documents, {len(queries)} queries")

    runs, latencies = _run_modes_interleaved(
        {"hybrid-rrf": hybrid, "graph-hybrid-ppr": graph, "router-relative-margin": router},
        queries,
        top_k=100,
    )
    routed = sum(
        1
        for qid in runner.query_ids
        if _relative_margin(runs["hybrid-rrf"][qid]) < args.margin_threshold
    )
    records = [
        _record("hybrid-rrf", runs["hybrid-rrf"], latencies["hybrid-rrf"], runner.qrels, 0),
        _record(
            "graph-hybrid-ppr",
            runs["graph-hybrid-ppr"],
            latencies["graph-hybrid-ppr"],
            runner.qrels,
            len(runner.query_ids),
        ),
        _record(
            "router-relative-margin",
            runs["router-relative-margin"],
            latencies["router-relative-margin"],
            runner.qrels,
            routed,
        ),
    ]
    for row in records:
        metrics = row["metrics"]
        latency = row["latency"]
        print(
            f"  [{row['config']:<24}] nDCG@10={metrics.get('nDCG@10', 0):.4f} "
            f"R@100={metrics.get('Recall@100', 0):.4f} "
            f"mean={latency['mean_ms']:.1f}ms p95={latency['p95_ms']:.1f}ms "
            f"graph={row['graph_fraction']:.2%}"
        )

    # Post-hoc policy sensitivity: metrics are replayed from the recorded runs.
    sensitivity = []
    for threshold in thresholds:
        chosen: dict[str, dict[str, float]] = {}
        count = 0
        for qid in runner.query_ids:
            use_graph = _relative_margin(runs["hybrid-rrf"][qid]) < threshold
            count += int(use_graph)
            chosen[qid] = runs["graph-hybrid-ppr" if use_graph else "hybrid-rrf"][qid]
        metrics = evaluate(chosen, runner.qrels)
        sensitivity.append(
            {
                "margin_threshold": threshold,
                "graph_routed": count,
                "graph_fraction": round(count / max(len(runner.query_ids), 1), 4),
                "nDCG@10": metrics.get("nDCG@10", 0.0),
                "Recall@100": metrics.get("Recall@100", 0.0),
                "SF@10": round(supporting_fact_recall(chosen, runner.qrels, 10), 4),
            }
        )

    # Feature correlations against the per-query graph-vs-hybrid nDCG delta.
    extractor = router_graph.graph_obj.extractor
    feature_rows: list[dict[str, float]] = []
    for qid in runner.query_ids:
        seeds = sorted(runs["hybrid-rrf"][qid].items(), key=lambda kv: -kv[1])[:30]
        features = query_features(queries[qid], seeds, extractor=extractor)
        delta = ndcg_at_k(runs["graph-hybrid-ppr"][qid], runner.qrels[qid], 10) - ndcg_at_k(
            runs["hybrid-rrf"][qid], runner.qrels[qid], 10
        )
        feature_rows.append(
            {
                "delta": delta,
                "relative_margin": features["relative_margin"],
                "tokens": features["tokens"],
                "entities": features["entities"],
                "is_question": float(features["is_question"]),
            }
        )
    deltas = [row["delta"] for row in feature_rows]
    correlations = {
        key: round(_correlation([row[key] for row in feature_rows], deltas), 4)
        for key in ("relative_margin", "tokens", "entities", "is_question")
    }

    return {
        "dataset": name,
        "documents": len(runner.doc_ids),
        "queries": len(runner.query_ids),
        "hops": args.hops,
        "margin_threshold": args.margin_threshold,
        "extractor": router_graph.graph_obj.stats()["extractor"],
        "records": records,
        "sensitivity": sensitivity,
        "feature_correlation_with_graph_delta": correlations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="scifact,hotpotqa-mini")
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--margin-threshold", type=float, default=0.02)
    parser.add_argument(
        "--graph-extractor",
        default="blank",
        choices=["auto", "spacy", "blank", "regex"],
    )
    parser.add_argument("--graph-model", default="en_core_web_sm")
    args = parser.parse_args(argv)

    thresholds = [0.0, 0.002, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.07, 0.1, 1.0]
    names = [name.strip() for name in args.datasets.split(",") if name.strip()]
    datasets = [evaluate_dataset(args, name, thresholds) for name in names]
    payload = {
        "datasets": datasets,
        "provenance": {
            "git_sha": git_sha(),
            "git_dirty": git_dirty(),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hardware": hardware_info(),
            "command": " ".join(sys.argv),
            "seed": 42,
        },
    }
    out = RESULTS_DIR / "query_routing.json"
    write_json(out, payload)
    print("\nwrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
