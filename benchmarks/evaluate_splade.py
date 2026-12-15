"""Evaluate SPLADE-style learned sparse retrieval alone and in RRF fusion.

    python benchmarks/evaluate_splade.py --datasets scifact

Builds (or loads) the SPLADE corpus matrix, runs dense, BM25, SPLADE, hybrid
and fusion modes interleaved over the same queries, and writes
``results/<dataset>/splade_comparison.json``. A weight sensitivity over the
recorded top-100 component rankings is included so a single equal-weight result
is not mistaken for a tuned one.
"""

from __future__ import annotations

import argparse
import random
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
from neuralsearch.hybrid.retriever import HybridRetriever  # noqa: E402
from neuralsearch.hybrid.rrf import reciprocal_rank_fusion  # noqa: E402
from neuralsearch.lexical.splade import (  # noqa: E402
    DEFAULT_SPLADE_MAX_LENGTH,
    DEFAULT_SPLADE_MODEL,
)


def _run_modes_interleaved(
    retrievers: dict[str, Any],
    queries: dict[str, str],
    top_k: int = 100,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, list[float]]]:
    """Search each query once per mode, rotating mode order to spread drift."""
    names = list(retrievers)
    runs: dict[str, dict[str, dict[str, float]]] = {name: {} for name in names}
    latencies: dict[str, list[float]] = {name: [] for name in names}
    for retriever in retrievers.values():
        retriever.search("warmup query", k=top_k)
    for index, (qid, query) in enumerate(queries.items()):
        shift = index % len(names)
        for name in names[shift:] + names[:shift]:
            started = time.perf_counter()
            hits = retrievers[name].search(query, k=top_k)
            latencies[name].append((time.perf_counter() - started) * 1000.0)
            runs[name][qid] = {doc_id: float(score) for doc_id, score in hits}
    return runs, latencies


def _ranking(run: dict[str, dict[str, float]], qid: str) -> list[tuple[str, float]]:
    scores = run[qid]
    return sorted(scores.items(), key=lambda kv: -kv[1])


def _replay(
    components: list[dict[str, dict[str, float]]],
    weights: list[float],
    query_ids: list[str],
    qrels: dict[str, dict[str, int]],
    k_rrf: int = 60,
) -> dict[str, float]:
    chosen: dict[str, dict[str, float]] = {}
    for qid in query_ids:
        rankings = [_ranking(component, qid) for component in components]
        fused = reciprocal_rank_fusion(rankings, k=k_rrf, weights=weights, top_k=100)
        chosen[qid] = dict(fused)
    return evaluate(chosen, qrels)


def _paired_bootstrap(
    candidate: dict[str, dict[str, float]],
    baseline: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
    query_ids: list[str],
    k: int = 10,
    samples: int = 2000,
    seed: int = 42,
) -> dict[str, float | list[float]]:
    """Bootstrap the mean per-query nDCG@k difference against a baseline."""
    deltas = [
        ndcg_at_k(candidate[qid], qrels[qid], k) - ndcg_at_k(baseline[qid], qrels[qid], k)
        for qid in query_ids
    ]
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        sample = [rng.choice(deltas) for _ in deltas]
        means.append(statistics.mean(sample))
    means.sort()
    return {
        "mean_delta": round(statistics.mean(deltas), 4),
        "ci95": [round(means[int(0.025 * samples)], 4), round(means[int(0.975 * samples)], 4)],
        "wins": sum(1 for value in deltas if value > 1e-12),
        "losses": sum(1 for value in deltas if value < -1e-12),
        "ties": sum(1 for value in deltas if abs(value) <= 1e-12),
    }


def _summary(
    config: str,
    run: dict[str, dict[str, float]],
    latencies_ms: list[float],
    qrels: dict[str, dict[str, int]],
    index: dict[str, Any],
) -> dict[str, Any]:
    return {
        "config": config,
        "metrics": evaluate(run, qrels),
        "latency": latency_stats(latencies_ms),
        "supporting_fact_recall": {
            f"@{k}": round(supporting_fact_recall(run, qrels, k), 4) for k in (2, 5, 10)
        },
        "index": index,
    }


def evaluate_dataset(args: argparse.Namespace, name: str) -> dict[str, Any]:
    print(f"\n=== {name} ===")
    runner = BenchmarkRunner(name, limit_queries=args.limit_queries, device=args.device)
    bm25 = runner.bm25()
    dense_label = f"dense-{runner.encoder().name}-flat"
    dense_stats = runner.dense("flat").stats()
    splade_stats = runner.splade(
        model=args.splade_model, max_length=args.max_length, threads=args.threads
    ).stats()
    print(
        f"{len(runner.doc_ids)} documents, {len(runner.query_ids)} queries; "
        f"SPLADE {splade_stats['nonzeros']} nonzeros, "
        f"{splade_stats['avg_terms_per_doc']} terms/doc, build {splade_stats['build_time_s']:.1f}s"
    )

    def dense_retriever(label: str) -> Any:
        return runner.dense("flat", label=label)

    def splade_retriever(label: str) -> Any:
        return runner.splade(
            model=args.splade_model,
            label=label,
            max_length=args.max_length,
            threads=args.threads,
        )

    retrievers: dict[str, Any] = {
        "bm25": runner.bm25(label="bm25"),
        dense_label: dense_retriever(dense_label),
        "splade": splade_retriever("splade"),
        "hybrid-rrf": HybridRetriever(
            [runner.bm25(), dense_retriever(dense_label)], label="hybrid-rrf"
        ),
        "hybrid-splade-rrf": HybridRetriever(
            [runner.bm25(), dense_retriever(dense_label), splade_retriever("splade")],
            label="hybrid-splade-rrf",
        ),
        "dense-splade-rrf": HybridRetriever(
            [dense_retriever(dense_label), splade_retriever("splade")],
            label="dense-splade-rrf",
        ),
        "bm25-splade-rrf": HybridRetriever(
            [runner.bm25(), splade_retriever("splade")], label="bm25-splade-rrf"
        ),
    }
    queries = {qid: runner.dataset.queries[qid] for qid in runner.query_ids}
    runs, latencies = _run_modes_interleaved(retrievers, queries, top_k=100)

    stats_by_config = {
        "bm25": bm25.stats(),
        dense_label: dense_stats,
        "splade": splade_stats,
        "hybrid-rrf": retrievers["hybrid-rrf"].stats(),
        "hybrid-splade-rrf": retrievers["hybrid-splade-rrf"].stats(),
        "dense-splade-rrf": retrievers["dense-splade-rrf"].stats(),
        "bm25-splade-rrf": retrievers["bm25-splade-rrf"].stats(),
    }
    records = [
        _summary(config, runs[config], latencies[config], runner.qrels, stats_by_config[config])
        for config in retrievers
    ]
    for record in records:
        metrics = record["metrics"]
        latency = record["latency"]
        print(
            f"  [{record['config']:<24}] nDCG@10={metrics.get('nDCG@10', 0):.4f} "
            f"R@100={metrics.get('Recall@100', 0):.4f} "
            f"mean={latency['mean_ms']:.1f}ms p95={latency['p95_ms']:.1f}ms"
        )

    # Replay fusion weights from the exact top-100 component runs above.
    components = [runs["bm25"], runs[dense_label], runs["splade"]]
    hybrid_weights = [
        {
            "weights": [1.0, 1.0, weight],
            "nDCG@10": metrics.get("nDCG@10", 0.0),
            "Recall@100": metrics.get("Recall@100", 0.0),
        }
        for weight in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
        for metrics in [
            _replay(components, [1.0, 1.0, weight], runner.query_ids, runner.qrels)
        ]
    ]
    dense_splade_weights = [
        {
            "weights": [1.0, weight],
            "nDCG@10": metrics.get("nDCG@10", 0.0),
            "Recall@100": metrics.get("Recall@100", 0.0),
        }
        for weight in (0.25, 0.5, 0.75, 1.0, 1.5)
        for metrics in [
            _replay(
                [runs[dense_label], runs["splade"]],
                [1.0, weight],
                runner.query_ids,
                runner.qrels,
            )
        ]
    ]

    comparisons = {
        "hybrid-splade-rrf_vs_hybrid-rrf": _paired_bootstrap(
            runs["hybrid-splade-rrf"], runs["hybrid-rrf"], runner.qrels, runner.query_ids
        ),
        "dense-splade-rrf_vs_dense-flat": _paired_bootstrap(
            runs["dense-splade-rrf"], runs[dense_label], runner.qrels, runner.query_ids
        ),
        "hybrid-splade-rrf_vs_dense-flat": _paired_bootstrap(
            runs["hybrid-splade-rrf"], runs[dense_label], runner.qrels, runner.query_ids
        ),
        "dense-splade-rrf_vs_hybrid-splade-rrf": _paired_bootstrap(
            runs["dense-splade-rrf"], runs["hybrid-splade-rrf"], runner.qrels, runner.query_ids
        ),
    }
    for name, comparison in comparisons.items():
        print(
            f"  {name}: delta={comparison['mean_delta']:+.4f} "
            f"CI={comparison['ci95']} W/L/T="
            f"{comparison['wins']}/{comparison['losses']}/{comparison['ties']}"
        )

    return {
        "dataset": name,
        "documents": len(runner.doc_ids),
        "queries": len(runner.query_ids),
        "splade_model": args.splade_model,
        "splade_max_length": args.max_length,
        "records": records,
        "paired_bootstrap": comparisons,
        "hybrid_splade_weight_sensitivity": hybrid_weights,
        "dense_splade_weight_sensitivity": dense_splade_weights,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="scifact")
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--splade-model", default=DEFAULT_SPLADE_MODEL)
    parser.add_argument("--max-length", type=int, default=DEFAULT_SPLADE_MAX_LENGTH)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args(argv)

    names = [name.strip() for name in args.datasets.split(",") if name.strip()]
    provenance = {
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware_info(),
        "command": " ".join(sys.argv),
        "seed": 42,
    }
    for name in names:
        dataset = evaluate_dataset(args, name)
        out = RESULTS_DIR / name / "splade_comparison.json"
        write_json(out, {"dataset": dataset, "provenance": provenance})
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
