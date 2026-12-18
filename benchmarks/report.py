"""Build the results tables and plots from the JSON records in results/.

    python benchmarks/report.py

Outputs
-------
* ``results/TABLES.md``   -- the main table, ablations and the HNSW sweep
* ``results/recall_qps.png`` -- recall@10 versus QPS for every ANN backend
* ``results/ablation.png``   -- RRF k and rerank depth sweeps
* ``results/<dataset>/significance.json`` -- every config against the best one,
  paired randomisation test with Holm correction, when the records hold
  per-query values
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neuralsearch.config import RESULTS_DIR  # noqa: E402
from neuralsearch.eval.significance import Comparison, compare_records  # noqa: E402

METRIC_KEYS = ["nDCG@10", "Recall@100", "MRR@10", "P@10"]


def load_records(dataset_dir: Path) -> list[dict]:
    records = []
    for path in sorted(dataset_dir.glob("*.json")):
        if path.name in {"hnsw_sweep.json", "ablation.json", "significance.json"}:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if "metrics" in data:
            records.append(data)
    return sorted(records, key=lambda r: -r["metrics"].get("nDCG@10", 0))


def main_table(records: list[dict], dataset: str) -> str:
    header = (
        "| Config | nDCG@10 | Recall@100 | MRR@10 | P@10 | p95 (ms) | QPS | "
        "Index (MB) | Build (s) |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|"
    rows = []
    for record in records:
        metrics = record["metrics"]
        latency = record["latency"]
        index = record["index"]
        rows.append(
            "| {config} | {ndcg:.4f} | {recall:.4f} | {mrr:.4f} | {p10:.4f} | {p95:.1f} | "
            "{qps:.1f} | {size:.1f} | {build:.1f} |".format(
                config=record["config"],
                ndcg=metrics.get("nDCG@10", 0),
                recall=metrics.get("Recall@100", 0),
                mrr=metrics.get("MRR@10", 0),
                p10=metrics.get("P@10", 0),
                p95=latency.get("p95_ms", 0),
                qps=latency.get("qps", 0),
                size=index.get("size_bytes", 0) / 1e6,
                build=index.get("build_time_s", 0),
            )
        )
    return f"### {dataset}\n\n{header}\n{sep}\n" + "\n".join(rows)


def multihop_table(records: list[dict]) -> str:
    """Recall@2 and Recall@5, the usual multi-hop retrieval metrics."""
    rows = [r for r in records if "Recall@2" in r["metrics"]]
    if not rows:
        return ""
    lines = ["| Config | Recall@2 | Recall@5 | Recall@100 |", "|---|---|---|---|"]
    for record in sorted(rows, key=lambda r: -r["metrics"]["Recall@5"]):
        m = record["metrics"]
        lines.append(
            f"| {record['config']} | {m['Recall@2']:.4f} | {m['Recall@5']:.4f} | "
            f"{m.get('Recall@100', 0):.4f} |"
        )
    return "\n".join(lines)


def significance(records: list[dict], metric: str = "nDCG@10") -> list[Comparison]:
    """Every config with per-query values against the best one on ``metric``."""
    scored = [r for r in records if r.get("per_query")]
    if len(scored) < 2:
        return []
    best = max(scored, key=lambda r: r["metrics"].get(metric, 0))
    return compare_records(scored, baseline=str(best["config"]), metric=metric)


def significance_table(comparisons: list[Comparison]) -> str:
    """Markdown rows: delta against the best config, its CI and the Holm p-value."""
    if not comparisons:
        return ""
    first = comparisons[0]
    lines = [
        f"Against **{first.baseline}** on {first.metric}, {first.queries} queries; "
        "paired randomisation test, 10,000 samples, Holm-corrected. "
        "A row marked ✗ is significantly worse at 5 %.",
        "",
        "| Config | Δ | 95 % CI | p (Holm) | wins / losses / ties | |",
        "|---|---|---|---|---|---|",
    ]
    for c in sorted(comparisons, key=lambda c: -c.delta):
        mark = "✗" if c.significant and c.delta < 0 else ("✓" if c.significant else "=")
        lines.append(
            f"| {c.system} | {c.delta:+.4f} | {c.ci_low:+.4f} to {c.ci_high:+.4f} | "
            f"{c.p_holm:.4f} | {c.wins} / {c.losses} / {c.ties} | {mark} |"
        )
    return "\n".join(lines)


def sweep_table(sweep: dict) -> str:
    header = "| Backend | efSearch | Recall@10 | QPS | Build (s) | Index (MB) |"
    sep = "|---|---|---|---|---|---|"
    rows = []
    for row in sorted(sweep["results"], key=lambda r: (r["backend"], r["ef_search"])):
        rows.append(
            f"| {row['backend']} | {row['ef_search']} | {row['recall']:.4f} | {row['qps']:.0f} | "
            f"{row['build_time_s']:.1f} | {row['size_bytes'] / 1e6:.1f} |"
        )
    config = sweep["config"]
    return (
        f"### HNSW sweep ({sweep['dataset']}, M={config['M']}, "
        f"efConstruction={config['ef_construction']}, {config['vectors']} vectors, "
        f"{sweep['results'][0]['queries'] if sweep['results'] else 0} queries)\n\n"
        f"{header}\n{sep}\n" + "\n".join(rows)
    )


def ablation_table(ablation: dict) -> str:
    lines = [f"### Ablations ({ablation['dataset']})", ""]
    lines.append("**RRF k**")
    lines.append("| k | nDCG@10 |")
    lines.append("|---|---|")
    for row in ablation.get("rrf_k", []):
        lines.append(f"| {row['k']} | {row['nDCG@10']:.4f} |")
    lines.append("")
    lines.append("**Rerank depth**")
    lines.append("| depth | nDCG@10 |")
    lines.append("|---|---|")
    for row in ablation.get("rerank_depth", []):
        lines.append(f"| {row['depth']} | {row['nDCG@10']:.4f} |")
    return "\n".join(lines)


def plot_sweep(sweeps: list[dict], out: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return False

    fig, ax = plt.subplots(figsize=(7, 4.5))
    markers = {"own-hnsw-python": "o", "own-hnsw-cpp": "P", "hnswlib": "s", "faiss-hnsw": "^"}
    for sweep in sweeps:
        by_backend: dict[str, list[dict]] = {}
        for row in sweep["results"]:
            by_backend.setdefault(row["backend"], []).append(row)
        for backend, rows in by_backend.items():
            rows = sorted(rows, key=lambda r: r["qps"])
            ax.plot(
                [r["qps"] for r in rows],
                [r["recall"] for r in rows],
                marker=markers.get(backend, "x"),
                label=f"{backend} ({sweep['dataset']})",
                linewidth=1.4,
            )
    ax.set_xscale("log")
    ax.set_xlabel("Queries per second (log scale)")
    ax.set_ylabel("Recall@10 vs exact")
    ax.set_title("Recall vs QPS: our HNSW against hnswlib and FAISS")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return True


def plot_ablation(ablations: list[dict], out: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ablation in ablations:
        if ablation.get("rrf_k"):
            axes[0].plot(
                [r["k"] for r in ablation["rrf_k"]],
                [r["nDCG@10"] for r in ablation["rrf_k"]],
                marker="o",
                label=ablation["dataset"],
            )
        if ablation.get("rerank_depth"):
            axes[1].plot(
                [r["depth"] for r in ablation["rerank_depth"]],
                [r["nDCG@10"] for r in ablation["rerank_depth"]],
                marker="s",
                label=ablation["dataset"],
            )
    axes[0].set_title("RRF k sweep")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("nDCG@10")
    axes[1].set_title("Rerank depth sweep")
    axes[1].set_xlabel("depth")
    axes[1].set_ylabel("nDCG@10")
    for axis in axes:
        axis.grid(alpha=0.3)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return True


def main() -> int:
    sections: list[str] = ["# Benchmark results", ""]
    sweeps: list[dict] = []
    ablations: list[dict] = []

    for dataset_dir in sorted(p for p in RESULTS_DIR.iterdir() if p.is_dir()):
        records = load_records(dataset_dir)
        if records:
            sections.append(main_table(records, dataset_dir.name))
            sections.append("")
            hops = multihop_table(records)
            if hops:
                sections.extend(["Multi-hop recall:", "", hops, ""])
            comparisons = significance(records)
            if comparisons:
                sections.extend([significance_table(comparisons), ""])
                (dataset_dir / "significance.json").write_text(
                    json.dumps([c.as_dict() for c in comparisons], indent=2) + "\n",
                    encoding="utf-8",
                )
            provenance = records[0].get("provenance", {})
            hardware = provenance.get("hardware", {})
            sections.append(
                f"_Run {provenance.get('timestamp', '?')} · git {provenance.get('git_sha', '?')}"
                f"{' (dirty)' if provenance.get('git_dirty') else ''} · "
                f"{hardware.get('gpu') or hardware.get('processor')} · "
                f"torch {hardware.get('torch')} · seed {provenance.get('seed')}_\n"
            )
        sweep_path = dataset_dir / "hnsw_sweep.json"
        if sweep_path.exists():
            sweeps.append(json.loads(sweep_path.read_text(encoding="utf-8")))
        ablation_path = dataset_dir / "ablation.json"
        if ablation_path.exists():
            ablations.append(json.loads(ablation_path.read_text(encoding="utf-8")))

    if sweeps:
        sections.append("## HNSW recall vs QPS\n")
        sections.extend(sweep_table(sweep) + "\n" for sweep in sweeps)
    if ablations:
        sections.append("## Ablations\n")
        sections.extend(ablation_table(ablation) + "\n" for ablation in ablations)

    out = RESULTS_DIR / "TABLES.md"
    out.write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(f"wrote {out}")

    if sweeps and plot_sweep(sweeps, RESULTS_DIR / "recall_qps.png"):
        print(f"wrote {RESULTS_DIR / 'recall_qps.png'}")
    if ablations and plot_ablation(ablations, RESULTS_DIR / "ablation.png"):
        print(f"wrote {RESULTS_DIR / 'ablation.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
