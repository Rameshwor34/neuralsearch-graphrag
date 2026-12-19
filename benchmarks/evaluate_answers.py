"""Answer-faithfulness evaluation over a labelled question set.

Runs the answer layer (``/answer`` logic via :class:`neuralsearch.rag.answer.Answerer`)
over every question in a :class:`neuralsearch.eval.qa_dataset.QADataset`, scores
each answer with :func:`neuralsearch.rag.evaluate.score_answer`, and writes one
JSON record per query plus a summary. Records carry per-query faithfulness,
citation precision, answer EM/F1/containment and refusal, so the numbers can be
plotted, compared across configs and added to an experiment registry.

Examples::

    python benchmarks/evaluate_answers.py --dataset scifact --mode hybrid --max-queries 200
    python benchmarks/evaluate_answers.py --dataset scifact --mode colbert --max-queries 200 \
        --out results/scifact/answer_eval_colbert.json --experiment scifact-answers

The output record mirrors ``neuralsearch.retrieval.save_record`` so the same
``scripts/export_results.py`` and ``python -m neuralsearch.experiment add`` tooling
applies to answer rows as to retrieval rows.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neuralsearch.bench.pipeline import BenchmarkRunner  # noqa: E402
from neuralsearch.config import set_seed, write_json  # noqa: E402
from neuralsearch.data.beir import load_beir  # noqa: E402
from neuralsearch.eval.qa_dataset import QADataset, from_beir  # noqa: E402
from neuralsearch.rag.answer import Answerer  # noqa: E402
from neuralsearch.rag.evaluate import score_answer  # noqa: E402

DEFAULT_MAX_QUERIES = 200
DEFAULT_K = 20


def _qrels_for(dataset_name: str) -> dict[str, dict[str, int]]:
    beir = load_beir(dataset_name, split="test")
    return beir.filtered_qrels()


def evaluate(
    dataset_name: str,
    mode: str,
    max_queries: int = DEFAULT_MAX_QUERIES,
    k: int = DEFAULT_K,
    seed: int = 42,
    retrievers: dict[str, Any] | None = None,
    texts: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run the answer layer over the dataset and return rows + summary."""
    set_seed(seed)
    beir = load_beir(dataset_name, split="test")
    qa = from_beir(beir, max_queries=max_queries)
    qrels = beir.filtered_qrels()

    if retrievers is None or texts is None:
        runner = BenchmarkRunner(beir, seed=seed)
        retrievers = retrievers or {}
        if mode not in retrievers:
            retrievers[mode] = _mode_retriever(runner, mode)
        texts = texts or runner.text_by_id

    answerer = Answerer(retrievers, texts)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for item in qa.items:
        gold = qrels.get(item.qid, {})
        answer = answerer.answer(item.question, mode=mode, k=k)
        row = score_answer(answer, gold, item.answers)
        row["qid"] = item.qid
        row["dataset"] = dataset_name
        rows.append(row)

    summary = _summarise(rows, qa, mode, dataset_name, time.perf_counter() - started)
    return {
        "dataset": dataset_name,
        "mode": mode,
        "queries": len(rows),
        "answered": summary["answered"],
        "refused": summary["refused"],
        "mean_cited_precision": summary["mean_cited_precision"],
        "mean_faithfulness": summary["mean_faithfulness"],
        "mean_coverage": summary["mean_coverage"],
        "gold_in_evidence_rate": summary["gold_in_evidence_rate"],
        "latency": summary["latency"],
        "rows": rows,
    }


def _mode_retriever(runner: BenchmarkRunner, mode: str) -> Any:
    if mode == "bm25":
        return runner.bm25()
    if mode.startswith("dense"):
        kind = "flat"
        label = None
        if "-" in mode:
            _, kind, *_rest = mode.split("-")
            label = mode
        return runner.dense(kind, label=label or f"dense-{kind}-flat")
    if mode == "hybrid":
        return runner.hybrid()
    if mode == "colbert":
        return runner.colbert()
    if mode == "graph-hybrid-ppr":
        return runner.graph(runner.hybrid(), hops=2)
    if mode == "router":
        from neuralsearch.hybrid.router import RouterRetriever

        base = runner.hybrid()
        graph = runner.graph(base, hops=2).graph_obj
        return RouterRetriever(base, graph, label="router")
    raise ValueError(f"unknown mode {mode!r}")


def _summarise(
    rows: list[dict[str, Any]],
    qa: QADataset,
    mode: str,
    dataset_name: str,
    elapsed: float,
) -> dict[str, Any]:
    from neuralsearch.rag.evaluate import summarise

    base = summarise(rows)
    return {
        **base,
        "dataset": dataset_name,
        "mode": mode,
        "qa_source": qa.source,
        "qa_queries": len(qa.items),
        "qa_with_answers": len(qa.with_answers()),
        "wall_s": round(elapsed, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="scifact", help="BEIR dataset name")
    parser.add_argument("--mode", default="hybrid", help="retrieval mode to answer over")
    parser.add_argument("--max-queries", type=int, default=DEFAULT_MAX_QUERIES)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        default="",
        help="write the full record (rows + summary) to this JSON file",
    )
    parser.add_argument(
        "--experiment",
        default="",
        help="also add the record to this experiment (python -m neuralsearch.experiment)",
    )
    args = parser.parse_args(argv)

    record = evaluate(
        args.dataset,
        args.mode,
        max_queries=args.max_queries,
        k=args.k,
        seed=args.seed,
    )
    summary = {
        k: v
        for k, v in record.items()
        if k != "rows"
    }
    print(json.dumps(summary, indent=2))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        write_json(Path(args.out), record)
        print(f"wrote {args.out} ({len(record['rows'])} rows)")

    if args.experiment:
        from neuralsearch.experiment import ExperimentRegistry

        registry = ExperimentRegistry()
        registry.create(args.experiment, notes=f"answer eval: {args.dataset}@{args.mode}")
        registry.add_result(args.experiment, record)
        print(f"added answer eval to experiment {args.experiment}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
