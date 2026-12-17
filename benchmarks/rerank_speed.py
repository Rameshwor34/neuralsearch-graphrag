"""Reranking quality against CPU latency: int8, shorter inputs and a cascade.

    python benchmarks/rerank_speed.py --dataset scifact --queries 300

Every configuration reranks the same hybrid candidates for the same queries.
The hybrid ranking is computed once and shared, so the latency column is the
reranking cost alone. Configurations:

* ``minilm-d50``: MiniLM-L6 over 50 candidates (the default);
* ``bge-base-d50``: bge-reranker-base over 50, fp32, 512 tokens (the slow row);
* ``bge-base-d50-int8``: the same with int8 linear layers;
* ``bge-base-d50-int8-256``: int8 and 256 tokens;
* ``cascade-minilm50-bge20-int8``: MiniLM over 50, then int8 bge over its top 20.

Writes ``results/<dataset>/rerank_speed.json`` with nDCG@10, latency per
query and a paired randomisation test of each row against ``bge-base-d50``.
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
from neuralsearch.config import RESULTS_DIR, git_dirty, git_sha, hardware_info, write_json  # noqa: E402
from neuralsearch.eval.metrics import evaluate, latency_stats, per_query_metrics  # noqa: E402
from neuralsearch.eval.significance import compare, holm  # noqa: E402
from neuralsearch.rerank.cross_encoder import DEFAULT_MODEL, CrossEncoderReranker  # noqa: E402
from neuralsearch.rerank.retriever import RerankRetriever  # noqa: E402

BGE = "BAAI/bge-reranker-base"


class Fixed:
    """A first stage that returns precomputed hybrid hits."""

    name = "hybrid"

    def __init__(self, hits: dict[str, list[tuple[str, float]]]) -> None:
        self.hits = hits
        self.current = ""

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        return self.hits[self.current][:k]

    def stats(self) -> dict[str, Any]:
        return {"backend": "hybrid-precomputed"}


def configs(texts: dict[str, str], base: Fixed) -> dict[str, RerankRetriever]:
    minilm = CrossEncoderReranker(DEFAULT_MODEL, device="cpu")
    bge = CrossEncoderReranker(BGE, device="cpu")
    bge8 = CrossEncoderReranker(BGE, device="cpu", quantize=True)
    bge8_256 = CrossEncoderReranker(BGE, device="cpu", quantize=True, max_length=256)
    first = RerankRetriever(base, minilm, texts, depth=50)
    return {
        "minilm-d50": RerankRetriever(base, minilm, texts, depth=50),
        "bge-base-d50": RerankRetriever(base, bge, texts, depth=50),
        "bge-base-d50-int8": RerankRetriever(base, bge8, texts, depth=50),
        "bge-base-d50-int8-256": RerankRetriever(base, bge8_256, texts, depth=50),
        "cascade-minilm50-bge20-int8": RerankRetriever(first, bge8, texts, depth=20),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--threads", type=int, default=0, help="torch threads (0 keeps default)")
    args = parser.parse_args(argv)
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)

    runner = BenchmarkRunner(args.dataset, limit_queries=args.queries)
    hybrid = runner.hybrid()
    queries = {qid: runner.dataset.queries[qid] for qid in runner.query_ids}
    base = Fixed({qid: hybrid.search(text, k=100) for qid, text in queries.items()})
    systems = configs(runner.text_by_id, base)

    rows: dict[str, Any] = {}
    per_query: dict[str, dict[str, float]] = {}
    for name, retriever in systems.items():
        base.current = next(iter(queries))
        try:
            retriever.search(queries[base.current], k=10)  # load and warm the model
        except Exception as exc:  # one broken configuration should not lose the others
            print(f"  [{name:<28}] failed: {type(exc).__name__}: {exc}")
            rows[name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        run: dict[str, dict[str, float]] = {}
        latencies = []
        for qid, text in queries.items():
            base.current = qid
            started = time.perf_counter()
            hits = retriever.search(text, k=100)
            latencies.append((time.perf_counter() - started) * 1000.0)
            run[qid] = {doc_id: float(score) for doc_id, score in hits}
        metrics = evaluate(run, runner.qrels)
        per_query[name] = {q: m["nDCG@10"] for q, m in per_query_metrics(run, runner.qrels).items()}
        rows[name] = {"metrics": metrics, "latency": latency_stats(latencies)}
        lat = rows[name]["latency"]
        print(
            f"  [{name:<28}] nDCG@10={metrics['nDCG@10']:.4f} "
            f"mean={lat['mean_ms']:.0f}ms p95={lat['p95_ms']:.0f}ms"
        )

    reference = "bge-base-d50"
    others = [n for n in per_query if n != reference]
    if reference not in per_query:
        others = []
    comparisons = [compare(reference, n, per_query[reference], per_query[n]) for n in others]
    for c, p in zip(comparisons, holm([c.p_value for c in comparisons]), strict=True):
        row = c.as_dict()
        row["p_holm"] = round(p, 6)
        rows[c.system]["vs_bge_base_d50"] = row

    write_json(
        RESULTS_DIR / args.dataset / "rerank_speed.json",
        {
            "dataset": args.dataset,
            "queries": len(queries),
            "configs": rows,
            "provenance": {
                "git_sha": git_sha(),
                "git_dirty": git_dirty(),
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "hardware": hardware_info(),
                "command": " ".join(sys.argv),
                "seed": 42,
            },
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
