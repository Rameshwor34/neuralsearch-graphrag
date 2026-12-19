"""Evaluate dense + hybrid retrieval on FiQA.

    python benchmarks/evaluate_fiqa.py --batch-size 256

FiQA has 57,638 documents; encoding them on CPU takes about six hours at
~2.7 docs/s, so the corpus encoding is checkpointed per batch and resumable:

* Every finished batch is written to ``results/fiqa/dense_cache/fiqa.ckpt/`` as
  its own ``.npy``, and a manifest records which batches are complete.
* Re-running after an interruption continues from the last finished batch -- no
  encoded vector is ever recomputed.
* A changed corpus, model, revision, batch size or settings invalidates the
  checkpoint and forces a fresh encode (use ``--force`` to restart).

Once the cache is complete the script runs BM25, dense (flat and HNSW) and
hybrid RRF interleaved over the same queries and writes
``results/fiqa/dense_comparison.json`` with full provenance (git SHA, hardware,
timestamp, command, seed).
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
    set_seed,
    write_json,
)
from neuralsearch.dense.encoder import Encoder  # noqa: E402
from neuralsearch.dense.retriever import DenseRetriever  # noqa: E402
from neuralsearch.eval.metrics import evaluate, latency_stats, ndcg_at_k  # noqa: E402
from neuralsearch.hybrid.retriever import HybridRetriever  # noqa: E402
from neuralsearch.hybrid.rrf import reciprocal_rank_fusion  # noqa: E402

DEFAULT_BATCH_SIZE = 256
DEFAULT_TOP_K = 100


def _run_modes_interleaved(
    retrievers: dict[str, Any],
    queries: dict[str, str],
    top_k: int = DEFAULT_TOP_K,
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
        fused = reciprocal_rank_fusion(rankings, k=k_rrf, weights=weights, top_k=DEFAULT_TOP_K)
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
    deltas = [
        ndcg_at_k(candidate[qid], qrels[qid], k) - ndcg_at_k(baseline[qid], qrels[qid], k)
        for qid in query_ids
    ]
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        sample = [rng.choice(deltas) for _ in deltas]
        means.append(statistics.fmean(sample))
    means.sort()
    return {
        "mean_delta": round(statistics.fmean(deltas), 4),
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


def evaluate_fiqa(
    batch_size: int = DEFAULT_BATCH_SIZE,
    limit_docs: int | None = None,
    limit_queries: int | None = None,
    device: str = "auto",
    force: bool = False,
) -> dict[str, Any]:
    dataset_name = "fiqa"
    set_seed(42)

    runner = BenchmarkRunner(
        dataset_name,
        limit_queries=limit_queries,
        max_docs=limit_docs,
        device=device,
    )
    ids = list(runner.doc_ids)
    texts = list(runner.doc_texts)
    print(f"{len(ids)} documents, {len(runner.query_ids)} queries, device={device}")

    encoder = Encoder(model="bge-small-en-v1.5", device=device, show_progress=True)
    started = time.perf_counter()
    vectors = encoder.encode_corpus_resumable(
        dataset_name, texts, batch_size=batch_size, force=force
    )
    encode_s = time.perf_counter() - started
    print(f"  corpus encoded: {vectors.shape} in {encode_s:.1f} s")

    # BM25 (exact lexical reference).
    bm25 = runner.bm25()

    # Dense flat (exact recall reference) and dense HNSW (approximate, fast).
    dense_flat = DenseRetriever(encoder, ids, vectors, index_kind="flat", label="dense-flat")
    dense_hnsw = DenseRetriever(encoder, ids, vectors, index_kind="own-hnsw", label="dense-hnsw")

    retrievers: dict[str, Any] = {
        "bm25": bm25,
        "dense-flat": dense_flat,
        "dense-hnsw": dense_hnsw,
        "hybrid-rrf": HybridRetriever([bm25, dense_flat], label="hybrid-rrf"),
    }

    queries = {qid: runner.dataset.queries[qid] for qid in runner.query_ids}
    runs, latencies = _run_modes_interleaved(retrievers, queries, top_k=DEFAULT_TOP_K)

    stats_by_config = {
        "bm25": bm25.stats(),
        "dense-flat": dense_flat.stats(),
        "dense-hnsw": dense_hnsw.stats(),
        "hybrid-rrf": retrievers["hybrid-rrf"].stats(),
    }
    records = [
        _summary(config, runs[config], latencies[config], runner.qrels, stats_by_config[config])
        for config in retrievers
    ]
    for record in records:
        metrics = record["metrics"]
        latency = record["latency"]
        print(
            f"  [{record['config']:<16}] nDCG@10={metrics.get('nDCG@10', 0):.4f} "
            f"R@100={metrics.get('Recall@100', 0):.4f} "
            f"mean={latency['mean_ms']:.1f}ms p95={latency['p95_ms']:.1f}ms"
        )

    # Weight sensitivity: replay fusion from the exact component top-100 runs.
    components = [runs["bm25"], runs["dense-flat"]]
    hybrid_weights = []
    for weight in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        metrics = _replay(components, [1.0, weight], runner.query_ids, runner.qrels)
        hybrid_weights.append(
            {
                "weights": [1.0, weight],
                "nDCG@10": metrics.get("nDCG@10", 0.0),
                "Recall@100": metrics.get("Recall@100", 0.0),
            }
        )

    comparisons = {
        "hybrid-rrf_vs_dense-flat": _paired_bootstrap(
            runs["hybrid-rrf"], runs["dense-flat"], runner.qrels, runner.query_ids
        ),
        "dense-hnsw_vs_dense-flat": _paired_bootstrap(
            runs["dense-hnsw"], runs["dense-flat"], runner.qrels, runner.query_ids
        ),
    }
    for name, comparison in comparisons.items():
        print(
            f"  {name}: delta={comparison['mean_delta']:+.4f} "
            f"CI={comparison['ci95']} W/L/T="
            f"{comparison['wins']}/{comparison['losses']}/{comparison['ties']}"
        )

    provenance = {
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware_info(),
        "command": " ".join(sys.argv),
        "seed": 42,
        "device": device,
        "batch_size": batch_size,
        "encode_s": round(encode_s, 2),
    }
    payload = {
        "dataset": dataset_name,
        "documents": len(ids),
        "queries": len(runner.query_ids),
        "encoder": encoder.name,
        "encode_s": round(encode_s, 2),
        "vectors_shape": [int(vectors.shape[0]), int(vectors.shape[1])],
        "records": records,
        "paired_bootstrap": comparisons,
        "hybrid_weight_sensitivity": hybrid_weights,
        "provenance": provenance,
    }
    out = RESULTS_DIR / dataset_name / "dense_comparison.json"
    write_json(out, payload)
    print("wrote", out)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--limit-docs", type=int, default=None)
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force", action="store_true", help="restart the encode from scratch")
    args = parser.parse_args(argv)

    evaluate_fiqa(
        batch_size=args.batch_size,
        limit_docs=args.limit_docs,
        limit_queries=args.limit_queries,
        device=args.device,
        force=args.force,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
