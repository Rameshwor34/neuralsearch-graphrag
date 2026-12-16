"""Load test a running NeuralSearch service with concurrent searches.

    python benchmarks/load_test.py --url http://127.0.0.1:8000 --requests 400 \\
        --concurrency 16 --mode hybrid --max-p95-ms 1500

Sends ``--requests`` POST /search calls from ``--concurrency`` threads and
prints one JSON line: throughput, latency percentiles, status counts and the
share of answers served from the result cache. ``--unique`` (on by default)
adds the request number to each query, so the cache cannot hide the real work.
The exit code is 1 when any request fails or p95 is above ``--max-p95-ms``,
which lets CI use it as a gate.

Standard library only, so it runs from any machine with Python 3.10+.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

DEFAULT_QUERIES = [
    "refund to the original card",
    "how long does shipping take",
    "kettle warranty",
    "where do orders ship from",
    "two year guarantee",
    "returns and refunds policy",
]


def percentile(ordered: list[float], point: float) -> float:
    """Nearest-rank percentile of an already sorted list."""
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(-(-point * len(ordered) // 100)) - 1))
    return ordered[index]


def one_search(
    url: str, query: str, mode: str, k: int, api_key: str | None, timeout: float
) -> tuple[int, float, bool]:
    """``(status, seconds, cached)`` for one POST /search; status 0 is a network error."""
    body = json.dumps({"query": query, "mode": mode, "k": k}).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    request = urllib.request.Request(f"{url}/search", data=body, headers=headers)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode())
            return response.status, time.perf_counter() - started, bool(payload.get("cached"))
    except urllib.error.HTTPError as exc:
        return exc.code, time.perf_counter() - started, False
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, time.perf_counter() - started, False


def run(args: argparse.Namespace) -> dict[str, Any]:
    queries = args.query or DEFAULT_QUERIES
    url = args.url.rstrip("/")

    def task(index: int) -> tuple[int, float, bool]:
        query = queries[index % len(queries)]
        if args.unique:
            query = f"{query} {index}"
        return one_search(url, query, args.mode, args.k, args.api_key, args.timeout)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(task, range(args.requests)))
    wall = time.perf_counter() - started

    statuses = Counter(str(status) for status, _, _ in results)
    ok = sorted(seconds * 1000.0 for status, seconds, _ in results if status == 200)
    failed = args.requests - len(ok)
    p95 = percentile(ok, 95)
    return {
        "url": url,
        "mode": args.mode,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "wall_s": round(wall, 3),
        "throughput_rps": round(args.requests / wall, 2) if wall > 0 else 0.0,
        "latency_ms": {
            "p50": round(percentile(ok, 50), 2),
            "p95": round(p95, 2),
            "p99": round(percentile(ok, 99), 2),
            "max": round(ok[-1], 2) if ok else 0.0,
        },
        "statuses": dict(statuses),
        "failed": failed,
        "cached_share": round(sum(1 for *_, cached in results if cached) / args.requests, 3),
        "passed": failed == 0 and (args.max_p95_ms is None or p95 <= args.max_p95_ms),
        "max_p95_ms": args.max_p95_ms,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--mode", default="hybrid")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--query", action="append", help="repeat for several; default: a set")
    parser.add_argument(
        "--unique",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="add the request number to each query so the result cache is not hit",
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-p95-ms", type=float, default=None)
    parser.add_argument(
        "--api-key",
        default=os.environ.get("NEURALSEARCH_LOAD_TEST_KEY"),
        help="X-API-Key value (default: NEURALSEARCH_LOAD_TEST_KEY)",
    )
    args = parser.parse_args(argv)
    if args.requests < 1 or args.concurrency < 1:
        parser.error("--requests and --concurrency must be at least 1")
    report = run(args)
    print(json.dumps(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
