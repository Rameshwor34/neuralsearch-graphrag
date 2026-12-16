"""The retriever interface and the shared evaluation harness.

Every mode (BM25, dense, hybrid, rerank, graph) implements the same tiny
interface, so the benchmark script, the API and the tests all use one code path.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from neuralsearch.config import (
    DEFAULT_SEED,
    RESULTS_DIR,
    git_dirty,
    git_sha,
    hardware_info,
    write_json,
)
from neuralsearch.eval.metrics import (
    compact_per_query,
    evaluate,
    latency_stats,
    per_query_metrics,
)


@runtime_checkable
class Retriever(Protocol):
    """Search interface shared by every retrieval mode."""

    name: str

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(doc_id, score)`` pairs, best first."""
        ...

    def stats(self) -> dict[str, Any]:
        """Index metadata: backend, size, build time and tunables."""
        ...


@dataclass
class RunOutcome:
    """Everything a benchmark needs from one retriever on one dataset."""

    config: str
    dataset: str
    run: dict[str, dict[str, float]] = field(default_factory=dict)
    latencies_ms: list[float] = field(default_factory=list)
    index_stats: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def metrics(self, qrels: dict[str, dict[str, int]]) -> dict[str, float]:
        return evaluate(self.run, qrels)

    def record(
        self,
        qrels: dict[str, dict[str, int]],
        *,
        split: str = "test",
        top_k: int = 100,
        seed: int = DEFAULT_SEED,
        notes: str = "",
    ) -> dict[str, Any]:
        """Build the JSON record written to ``results/``."""
        return {
            "config": self.config,
            "dataset": self.dataset,
            "split": split,
            "top_k": top_k,
            "metrics": self.metrics(qrels),
            # Per-query values make paired significance tests possible later
            # without re-running the retriever (see neuralsearch.eval.significance).
            "per_query": compact_per_query(per_query_metrics(self.run, qrels)),
            "latency": latency_stats(self.latencies_ms),
            "index": self.index_stats,
            "provenance": {
                "git_sha": git_sha(),
                "git_dirty": git_dirty(),
                "seed": seed,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "hardware": hardware_info(),
            },
            "notes": notes,
            **self.extra,
        }


def run_queries(
    retriever: Retriever,
    queries: Sequence[tuple[str, str]],
    top_k: int = 100,
    progress: bool = True,
) -> tuple[dict[str, dict[str, float]], list[float]]:
    """Run every query, returning scores and per-query wall-clock latencies.

    Latency includes the full retriever path (encoding, index search, fusion),
    measured with ``perf_counter`` around a single query.
    """
    iterator: Any = queries
    if progress:
        from tqdm import tqdm

        iterator = tqdm(queries, desc=retriever.name, unit="q", leave=False)

    run: dict[str, dict[str, float]] = {}
    latencies: list[float] = []
    for qid, text in iterator:
        start = time.perf_counter()
        hits = retriever.search(text, k=top_k)
        latencies.append((time.perf_counter() - start) * 1000.0)
        run[qid] = {doc_id: float(score) for doc_id, score in hits}
    return run, latencies


def evaluate_retriever(
    retriever: Retriever,
    dataset: Any,
    config: str | None = None,
    top_k: int = 100,
    progress: bool = True,
) -> RunOutcome:
    """Run and score one retriever against a loaded dataset."""
    queries = [(qid, dataset.queries[qid]) for qid in dataset.queries if qid in dataset.qrels]
    run, latencies = run_queries(retriever, queries, top_k=top_k, progress=progress)
    return RunOutcome(
        config=config or retriever.name,
        dataset=dataset.name,
        run=run,
        latencies_ms=latencies,
        index_stats=retriever.stats(),
    )


def save_record(record: dict[str, Any], out_dir: Path | None = None) -> Path:
    """Persist a result record as ``results/<dataset>/<config>.json``."""
    root = Path(out_dir or RESULTS_DIR) / str(record["dataset"])
    path = root / f"{record['config']}.json"
    write_json(path, record)
    return path


def load_records(dataset: str, out_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load every saved record for a dataset, sorted by config name."""
    root = Path(out_dir or RESULTS_DIR) / dataset
    if not root.exists():
        return []
    import json

    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(root.glob("*.json"))]
    return [r for r in records if "metrics" in r]
