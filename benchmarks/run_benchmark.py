"""Run the full retrieval benchmark and write results/*.json plus tables.

Examples
--------
    python benchmarks/run_benchmark.py --datasets scifact
    python benchmarks/run_benchmark.py --all
    python benchmarks/run_benchmark.py --datasets fiqa --limit-queries 200 --skip-graph

Every number written to ``results/`` records the git SHA, seed, hardware and the
exact command that produced it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neuralsearch.bench.pipeline import BenchmarkRunner  # noqa: E402
from neuralsearch.config import RESULTS_DIR, write_json  # noqa: E402


def run_dataset(args: argparse.Namespace, name: str) -> dict:
    print(f"\n=== {name} ===")
    runner = BenchmarkRunner(
        name,
        model=args.model,
        device=args.device,
        limit_queries=args.limit_queries,
        max_docs=args.max_docs,
        graph_extractor=args.graph_extractor,
        graph_model=args.graph_model,
        rerank_model=args.rerank_model,
        rerank_int8=args.rerank_int8,
    )
    print(
        f"  {len(runner.doc_ids)} docs, {len(runner.query_ids)} queries, "
        f"model={runner.model}, device={args.device}"
    )

    bm25 = runner.bm25()
    runner.run(bm25, "bm25")

    if "dense" in args.modes:
        encoder_name = runner.encoder().name
        runner.run(runner.dense("flat"), f"dense-{encoder_name}-flat")
        if not args.skip_ann:
            # One record per core, with the compiler named in the label so the
            # table never mixes the Python and C++ HNSW numbers.
            ann_variants: list[tuple[str, str, dict]] = [
                ("hnswlib", "hnswlib", {}),
                ("own-hnsw", "own-hnsw-python", {"compiler": "python"}),
            ]
            try:
                from neuralsearch.hnsw.selector import available_backends

                if "cpp" in available_backends():
                    ann_variants.insert(1, ("own-hnsw", "own-hnsw-cpp", {"compiler": "cpp"}))
            except ImportError:  # pragma: no cover - numpy only fallback
                pass
            if args.skip_python_hnsw:
                # Pure-Python HNSW takes hours on large corpora; the C++ build
                # of the same algorithm is what a deployment would serve.
                ann_variants = [v for v in ann_variants if v[1] != "own-hnsw-python"]
            for kind, suffix, extra in ann_variants:
                label = f"dense-{encoder_name}-{suffix}"
                try:
                    runner.run(runner.dense(kind, label=label, **extra), label)
                except ImportError as exc:
                    print(f"  skipping {label}: {exc}")

    if "hybrid" in args.modes:
        hybrid = runner.hybrid()
        runner.run(hybrid, hybrid.name)  # carries the encoder when it is not the default
        if "rerank" in args.modes:
            # A non-default reranker gets its own label so the recorded
            # default row is never overwritten.
            label = "hybrid-rrf-rerank"
            if args.rerank_model:
                label += "-" + args.rerank_model.split("/")[-1]
            runner.run(runner.rerank(hybrid, depth=args.rerank_depth, label=label), label)

    if "graph" in args.modes and not args.skip_graph:
        try:
            graph_base = runner.graph(runner.hybrid())
            runner.run(graph_base, "graph-hybrid-ppr")
            if "rerank" in args.modes:
                # The graph mainly widens the candidate pool (Recall@100), so the
                # fair test is the same reranker over both pools.
                label = "graph-hybrid-ppr-rerank"
                if args.rerank_model:
                    label += "-" + args.rerank_model.split("/")[-1]
                runner.run(runner.rerank(graph_base, depth=args.rerank_depth, label=label), label)
            if args.query_entities > 0:
                label = "graph-hybrid-ppr-qe"
                graph = runner.graph(runner.hybrid(), label=label)
                graph.query_entity_weight = args.query_entities
                runner.run(graph, label)
            if args.title_links:
                label = "graph-hybrid-ppr-tl"
                linked = runner.graph(runner.hybrid(), label=label, title_links=True)
                runner.run(linked, label)
                if "rerank" in args.modes:
                    label = "graph-hybrid-ppr-tl-rerank"
                    if args.rerank_model:
                        label += "-" + args.rerank_model.split("/")[-1]
                    runner.run(runner.rerank(linked, depth=args.rerank_depth, label=label), label)
        except Exception as exc:  # graph build is the most fragile stage
            print(f"  graph mode failed: {exc}")

    if "colbert" in args.modes:
        try:
            colbert = runner.colbert()
            runner.run(colbert, colbert.name)
        except ImportError as exc:
            print(f"  skipping colbert: {exc}")

    if args.sweep and "dense" in args.modes and not args.skip_ann:
        sweep = runner.hnsw_sweep(
            efs=tuple(args.efs),
            n_queries=min(args.sweep_queries, len(runner.query_ids)),
        )
        write_json(RESULTS_DIR / name / "hnsw_sweep.json", sweep)

    if args.ablation and "hybrid" in args.modes:
        ablation = {"dataset": name, "rrf_k": [], "rerank_depth": []}
        for k_rrf in args.rrf_ks:
            record = runner.run(runner.hybrid(k_rrf=k_rrf, label=f"hybrid-rrf-k{k_rrf}"), None)
            ablation["rrf_k"].append({"k": k_rrf, "nDCG@10": record["metrics"]["nDCG@10"]})
        base = runner.hybrid()
        for depth in args.rerank_depths:
            record = runner.run(
                runner.rerank(base, depth=depth, label=f"hybrid-rrf-rerank-d{depth}"), None
            )
            ablation["rerank_depth"].append(
                {"depth": depth, "nDCG@10": record["metrics"]["nDCG@10"]}
            )
        write_json(RESULTS_DIR / name / "ablation.json", ablation)

    print(runner.summary_table())
    return {"dataset": name, "configs": [r["config"] for r in runner.records]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="scifact", help="comma separated BEIR names")
    parser.add_argument("--all", action="store_true", help="scifact + fiqa, everything on")
    parser.add_argument(
        "--modes", default="bm25,dense,hybrid,rerank,graph", help="comma separated modes"
    )
    parser.add_argument("--model", default="bge-small-en-v1.5")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--skip-ann", action="store_true", help="flat dense index only")
    parser.add_argument("--skip-graph", action="store_true")
    parser.add_argument(
        "--skip-python-hnsw",
        action="store_true",
        help="leave out the pure-Python HNSW row (slow on large corpora)",
    )
    parser.add_argument(
        "--graph-extractor",
        default="blank",
        choices=["auto", "spacy", "blank", "regex"],
        help=(
            "entity backend: blank is the recorded default, auto/spacy use the spaCy "
            "model when installed, regex skips spaCy"
        ),
    )
    parser.add_argument("--graph-model", default="en_core_web_sm")
    parser.add_argument(
        "--query-entities",
        type=float,
        default=0.0,
        help="also run graph-hybrid-ppr-qe, giving query entities this share of the PPR seed mass",
    )
    parser.add_argument(
        "--title-links",
        action="store_true",
        help="also run graph-hybrid-ppr-tl, with every passage linked to its title entity",
    )
    parser.add_argument("--sweep", action="store_true", help="run the recall-vs-QPS sweep")
    parser.add_argument("--sweep-queries", type=int, default=100)
    parser.add_argument("--efs", type=int, nargs="+", default=[10, 20, 40, 80, 160, 320])
    parser.add_argument("--ablation", action="store_true", help="RRF k and rerank depth sweeps")
    parser.add_argument("--rrf-ks", type=int, nargs="+", default=[10, 30, 60, 100])
    parser.add_argument("--rerank-depths", type=int, nargs="+", default=[10, 25, 50, 100])
    parser.add_argument("--rerank-depth", type=int, default=50)
    parser.add_argument(
        "--rerank-model",
        default=None,
        help="cross-encoder to rerank with (default cross-encoder/ms-marco-MiniLM-L-6-v2)",
    )
    parser.add_argument(
        "--rerank-int8",
        action="store_true",
        help="int8 linear layers in the reranker (CPU only)",
    )
    args = parser.parse_args(argv)

    if args.all:
        args.datasets = "scifact,fiqa"
        args.modes = "bm25,dense,hybrid,rerank,graph"
        args.sweep = True
        args.ablation = True
    args.modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]

    names = [name.strip() for name in args.datasets.split(",") if name.strip()]
    summary = {"command": " ".join(sys.argv), "datasets": []}
    for name in names:
        summary["datasets"].append(run_dataset(args, name))

    write_json(RESULTS_DIR / "last_run.json", summary)
    print("\nWrote results to", RESULTS_DIR)
    print("Next: python benchmarks/report.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
