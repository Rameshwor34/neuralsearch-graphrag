"""Evaluate GraphRAG retrieval on FiQA.

    python benchmarks/evaluate_graph_fiqa.py --extractor blank

Builds (or loads from cache) the entity-passage graph for FiQA and runs
graph-hybrid-PPR retrieval over its queries, writing
``results/fiqa/graph_comparison.json`` with full provenance.

The blank/regex extractors build in a few minutes on CPU and reproduce the
measured SciFact numbers (39,961 entities, 74,317 edges at 5k docs; roughly
11x more on FiQA's 57,638 docs). The spaCy extractor (``--extractor spacy``)
extracts about 2.2x more entities and edges but takes about 25x longer --
roughly 1.9 hours on FiQA -- and moved nDCG@10 by only +0.001 on SciFact, so it
stays opt-in. The graph cache is keyed by extractor + model, so switching
extractors never silently reuses another graph, and re-running resumes from the
cached graph.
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
from neuralsearch.eval.metrics import evaluate, latency_stats  # noqa: E402

DEFAULT_EXTRACTOR = "blank"
DEFAULT_TOP_K = 100


def evaluate_graph_fiqa(
    extractor: str = DEFAULT_EXTRACTOR,
    model: str = "en_core_web_sm",
    limit_docs: int | None = None,
    limit_queries: int | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    dataset_name = "fiqa"
    from neuralsearch.config import set_seed

    set_seed(42)

    runner = BenchmarkRunner(
        dataset_name,
        limit_queries=limit_queries,
        max_docs=limit_docs,
        device=device,
        graph_extractor=extractor,
        graph_model=model,
    )
    ids = list(runner.doc_ids)
    print(f"{len(ids)} documents, {len(runner.query_ids)} queries, extractor={extractor}")

    # BM25 seeds the graph expansion (graph-hybrid-PPR).
    base = runner.bm25()

    started = time.perf_counter()
    graph_retriever = runner.graph(base, hops=2, extractor=extractor, model=model)
    build_s = time.perf_counter() - started
    print(f"  graph built/loaded in {build_s:.1f} s")

    retrievers: dict[str, Any] = {
        "bm25": base,
        f"graph-hybrid-ppr-{extractor}": graph_retriever,
    }

    queries = {qid: runner.dataset.queries[qid] for qid in runner.query_ids}

    def _search_all(retriever: Any) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for qid, query in queries.items():
            hits = retriever.search(query, k=DEFAULT_TOP_K)
            out[qid] = {doc_id: float(score) for doc_id, score in hits}
        return out

    runs: dict[str, dict[str, dict[str, float]]] = {}
    latencies: dict[str, list[float]] = {}
    for name, retriever in retrievers.items():
        latencies[name] = []
        per_query: dict[str, dict[str, float]] = {}
        for qid, query in queries.items():
            started = time.perf_counter()
            hits = retriever.search(query, k=DEFAULT_TOP_K)
            latencies[name].append((time.perf_counter() - started) * 1000.0)
            per_query[qid] = {doc_id: float(score) for doc_id, score in hits}
        runs[name] = per_query

    stats_by_config = {
        "bm25": base.stats(),
        f"graph-hybrid-ppr-{extractor}": graph_retriever.stats(),
    }
    records = [
        {
            "config": config,
            "metrics": evaluate(runs[config], runner.qrels),
            "latency": latency_stats(latencies[config]),
            "supporting_fact_recall": {
                f"@{k}": round(supporting_fact_recall(runs[config], runner.qrels, k), 4)
                for k in (2, 5, 10)
            },
            "index": stats_by_config[config],
        }
        for config in retrievers
    ]
    for record in records:
        metrics = record["metrics"]
        latency = record["latency"]
        print(
            f"  [{record['config']:<32}] nDCG@10={metrics.get('nDCG@10', 0):.4f} "
            f"R@100={metrics.get('Recall@100', 0):.4f} "
            f"mean={latency['mean_ms']:.1f}ms p95={latency['p95_ms']:.1f}ms"
        )

    provenance = {
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware_info(),
        "command": " ".join(sys.argv),
        "seed": 42,
        "device": device,
        "extractor": extractor,
        "model": model,
        "build_s": round(build_s, 2),
    }
    payload = {
        "dataset": dataset_name,
        "documents": len(ids),
        "queries": len(runner.query_ids),
        "extractor": extractor,
        "model": model,
        "build_s": round(build_s, 2),
        "records": records,
        "provenance": provenance,
    }
    out = RESULTS_DIR / dataset_name / f"graph_comparison_{extractor}.json"
    write_json(out, payload)
    print("wrote", out)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extractor",
        default=DEFAULT_EXTRACTOR,
        choices=["auto", "spacy", "blank", "regex"],
    )
    parser.add_argument("--model", default="en_core_web_sm")
    parser.add_argument("--limit-docs", type=int, default=None)
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    evaluate_graph_fiqa(
        extractor=args.extractor,
        model=args.model,
        limit_docs=args.limit_docs,
        limit_queries=args.limit_queries,
        device=args.device,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
