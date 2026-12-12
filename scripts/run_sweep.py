"""Run only the HNSW recall-vs-QPS sweep for one dataset.

    python scripts/run_sweep.py --dataset scifact --queries 60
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--queries", type=int, default=60)
    parser.add_argument("--efs", type=int, nargs="+", default=[10, 20, 40, 80, 160, 320])
    args = parser.parse_args(argv)

    runner = BenchmarkRunner(args.dataset)
    n_queries = min(args.queries, len(runner.query_ids))
    sweep = runner.hnsw_sweep(efs=tuple(args.efs), n_queries=n_queries)
    out = RESULTS_DIR / args.dataset / "hnsw_sweep.json"
    write_json(out, sweep)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
