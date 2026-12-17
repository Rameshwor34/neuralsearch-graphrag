"""End-to-end QA scores with a free extractive reader, per retriever.

    python benchmarks/reader_eval.py --datasets hotpotqa-1k,2wiki-1k,musique-1k

For every dataset with gold answers, each retriever's top-k passages go to the
same extractive reader (``neuralsearch.rag.reader``), and the answer is scored
with SQuAD-style EM and F1. Every system is compared with ``hybrid`` by a paired
bootstrap and randomization test, Holm-corrected. The reader is the same for all
systems, so differences come from retrieval. Absolute scores are not comparable
with LLM readers (see the module docstring of the reader).

Writes ``results/<dataset>/reader_eval.json``.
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
from neuralsearch.eval.answers import normalize_answer, score  # noqa: E402
from neuralsearch.eval.significance import compare, holm  # noqa: E402
from neuralsearch.rag.reader import DEFAULT_READER, ExtractiveReader  # noqa: E402

YES_NO = {"yes", "no"}


def systems(runner: BenchmarkRunner, args: argparse.Namespace) -> dict[str, Any]:
    """The retrievers to compare, keyed by label."""
    out: dict[str, Any] = {"bm25": runner.bm25(), "hybrid": runner.hybrid()}
    out["graph-hybrid-ppr"] = runner.graph(runner.hybrid())
    if args.title_links:
        out["graph-hybrid-ppr-tl"] = runner.graph(
            runner.hybrid(), label="graph-hybrid-ppr-tl", title_links=True
        )
    if args.query_entities > 0:
        graph = runner.graph(runner.hybrid(), label="graph-hybrid-ppr-qe")
        graph.query_entity_weight = args.query_entities
        out["graph-hybrid-ppr-qe"] = graph
    return out


def evaluate(name: str, args: argparse.Namespace, reader: ExtractiveReader) -> dict[str, Any]:
    print(f"\n=== {name} ===")
    runner = BenchmarkRunner(
        name, limit_queries=args.limit_queries, graph_extractor=args.graph_extractor
    )
    answers = runner.dataset.answers
    qids = [qid for qid in runner.query_ids if answers.get(qid)]
    if not qids:
        print("  no gold answers, skipped")
        return {}
    yes_no = {qid for qid in qids if {normalize_answer(a) for a in answers[qid]} & YES_NO}
    per_system: dict[str, dict[str, dict[str, float]]] = {}
    summary: dict[str, dict[str, Any]] = {}
    for label, retriever in systems(runner, args).items():
        started = time.perf_counter()
        rows: dict[str, dict[str, float]] = {}
        for qid in qids:
            question = runner.dataset.queries[qid]
            hits = retriever.search(question, k=args.k)
            passages = [runner.text_by_id.get(doc_id, "") for doc_id, _ in hits]
            reading = reader.read(question, passages)
            rows[qid] = score(reading.answer, answers[qid])
        per_system[label] = rows
        span = [qid for qid in qids if qid not in yes_no]
        summary[label] = {
            "queries": len(qids),
            "em": _mean(rows[q]["em"] for q in qids),
            "f1": _mean(rows[q]["f1"] for q in qids),
            "em_span_only": _mean(rows[q]["em"] for q in span),
            "f1_span_only": _mean(rows[q]["f1"] for q in span),
            "seconds": round(time.perf_counter() - started, 1),
        }
        s = summary[label]
        print(
            f"  [{label:<22}] EM={s['em']:.4f} F1={s['f1']:.4f} "
            f"(span-only EM={s['em_span_only']:.4f} F1={s['f1_span_only']:.4f}) {s['seconds']}s"
        )

    tests = []
    for metric in ("f1", "em"):
        base = {q: per_system["hybrid"][q][metric] for q in qids}
        for label, rows in per_system.items():
            if label == "hybrid":
                continue
            other = {q: rows[q][metric] for q in qids}
            tests.append(compare("hybrid", label, base, other, metric=metric.upper()).as_dict())
    adjusted = holm([t["p_value"] for t in tests])
    for test, p in zip(tests, adjusted, strict=True):
        test["p_holm"] = p
        print(
            f"  {test['metric']} {test['system']} vs hybrid: delta {test['delta']:+.4f} "
            f"[{test['ci_low']:+.4f}, {test['ci_high']:+.4f}] p_holm={p:.4f}"
        )

    record = {
        "dataset": name,
        "reader": reader.model,
        "k": args.k,
        "yes_no_queries": len(yes_no),
        "summary": summary,
        "significance": tests,
        "per_query": {label: rows for label, rows in per_system.items()},
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "hardware": hardware_info(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
    }
    write_json(RESULTS_DIR / name / "reader_eval.json", record)
    return record


def _mean(values: Any) -> float:
    items = list(values)
    return round(sum(items) / len(items), 4) if items else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="hotpotqa-1k,2wiki-1k,musique-1k")
    parser.add_argument("--model", default=DEFAULT_READER)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument(
        "--graph-extractor", default="blank", choices=["auto", "spacy", "blank", "regex"]
    )
    parser.add_argument("--title-links", action="store_true")
    parser.add_argument("--query-entities", type=float, default=0.0)
    args = parser.parse_args(argv)
    reader = ExtractiveReader(model=args.model, k=args.k)
    for name in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        evaluate(name, args, reader)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
