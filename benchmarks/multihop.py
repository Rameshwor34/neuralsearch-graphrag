"""Multi-hop evaluation: BM25, hybrid and GraphRAG on a HotpotQA/MuSiQue subset.

Metrics here are supporting-fact recall: the share of gold supporting passages
that appear in the top ``k``. A single-passage retriever has to find both facts
with the query words only; the graph retriever can walk from one to the other.

    python benchmarks/multihop.py --dataset hotpotqa-mini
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


def supporting_fact_recall(run: dict, qrels: dict, k: int) -> float:
    """Mean fraction of supporting passages found in the top ``k``."""
    values = []
    for qid, rel in qrels.items():
        gold = {doc for doc, score in rel.items() if score > 0}
        if not gold:
            continue
        top = set(sorted(run.get(qid, {}), key=lambda d: -run[qid][d])[:k])
        values.append(len(gold & top) / len(gold))
    return sum(values) / len(values) if values else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="hotpotqa-mini")
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--limit-queries", type=int, default=None)
    args = parser.parse_args(argv)

    runner = BenchmarkRunner(args.dataset, limit_queries=args.limit_queries, data_dir=ROOT / "data")
    print(f"{len(runner.doc_ids)} passages, {len(runner.query_ids)} questions")

    bm25 = runner.bm25()
    hybrid = runner.hybrid()
    graph = runner.graph(hybrid, hops=args.hops)

    records = []
    for retriever, config in ((bm25, "bm25"), (hybrid, "hybrid-rrf"), (graph, "graph-hybrid-ppr")):
        record = runner.run(retriever, config)
        record["supporting_fact_recall"] = {
            f"@{k}": round(
                supporting_fact_recall(
                    {
                        qid: dict(retriever.search(text, k=100))
                        for qid, text in runner.dataset.queries.items()
                    },
                    runner.qrels,
                    k,
                ),
                4,
            )
            for k in (2, 5, 10)
        }
        records.append(record)
        print(f"  {config}: {record['supporting_fact_recall']}")

    write_json(
        RESULTS_DIR / args.dataset / "multihop.json",
        {"dataset": args.dataset, "hops": args.hops, "records": records},
    )
    print("wrote", RESULTS_DIR / args.dataset / "multihop.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
