"""Export benchmark result records to CSV and LaTeX tables for research.

Reads the JSON records written by :func:`neuralsearch.retrieval.save_record`
(one per config under ``results/<dataset>/<config>.json``) and writes a
paper-ready table. CSV is one row per config; LaTeX uses booktabs with one
table per dataset.

Examples::

    python scripts/export_results.py --datasets scifact --format csv
    python scripts/export_results.py --all --format latex --output tables.tex
    python scripts/export_results.py --datasets scifact,fiqa \
        --metrics nDCG@10,Recall@100,MRR@10 --format latex

Each row carries the config, the requested metrics, p95 latency, index size and
build time; pass ``--include-provenance`` to also record git SHA, seed and
timestamp so a table can be traced back to the exact run.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

DEFAULT_METRICS = ["nDCG@10", "Recall@100", "MRR@10", "p95_ms"]
LATEX_ESCAPE = {
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}",
}


def _escape_latex(text: str) -> str:
    for ch, esc in LATEX_ESCAPE.items():
        text = text.replace(ch, esc)
    return text


def _fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if value is None:
        return "-"
    return str(value)


def collect_records(datasets: list[str]) -> list[dict[str, Any]]:
    """Load every result record for the given datasets (or all)."""
    records: list[dict[str, Any]] = []
    if not RESULTS_DIR.exists():
        return records
    target = set(d for d in datasets if d) if datasets else None
    for dataset_dir in sorted(RESULTS_DIR.iterdir()):
        if not dataset_dir.is_dir():
            continue
        if target is not None and dataset_dir.name not in target:
            continue
        for path in sorted(dataset_dir.glob("*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if "metrics" not in record:
                continue
            record["_file"] = path.name
            records.append(record)
    return records


def _row(record: dict[str, Any], metrics: list[str], provenance: bool) -> dict[str, str]:
    m = record.get("metrics", {})
    lat = record.get("latency", {})
    idx = record.get("index", {})
    prov = record.get("provenance", {})
    row: dict[str, str] = {
        "dataset": str(record.get("dataset", "")),
        "config": str(record.get("config", "")),
        "queries": _fmt(m.get("queries", record.get("query_count", ""))),
    }
    for metric in metrics:
        key = metric
        if key == "p95_ms":
            row[key] = _fmt(lat.get("p95_ms", ""), 1)
        elif key == "mean_ms":
            row[key] = _fmt(lat.get("mean_ms", ""), 2)
        elif key == "qps":
            row[key] = _fmt(lat.get("qps", ""), 1)
        elif key == "build_time_s":
            row[key] = _fmt(idx.get("build_time_s", ""), 2)
        elif key == "index_mb":
            row[key] = _fmt(idx.get("size_bytes", 0) / 1e6, 1)
        else:
            row[key] = _fmt(m.get(key, ""), 4)
    if provenance:
        row["git_sha"] = str(prov.get("git_sha", ""))[:12]
        row["git_dirty"] = _fmt(prov.get("git_dirty", ""))
        row["seed"] = str(prov.get("seed", ""))
        row["timestamp"] = str(prov.get("timestamp", ""))
    return row


def to_csv(records: list[dict[str, Any]], metrics: list[str], provenance: bool) -> str:
    rows = [_row(r, metrics, provenance) for r in records]
    rows.sort(key=lambda r: (r["dataset"], r["config"]))
    fields = ["dataset", "config", "queries", *metrics]
    if provenance:
        fields += ["git_sha", "git_dirty", "seed", "timestamp"]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue()


def to_latex(records: list[dict[str, Any]], metrics: list[str], provenance: bool) -> str:
    rows = [_row(r, metrics, provenance) for r in records]
    rows.sort(key=lambda r: (r["dataset"], r["config"]))
    by_dataset: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_dataset.setdefault(row["dataset"], []).append(row)

    out: list[str] = []
    col_spec = "ll" + "r" * len(metrics)
    header = ["Dataset", "Config"] + [m.replace("@", "@").replace("_", " ") for m in metrics]
    if provenance:
        col_spec += "c" * 4
        header += ["git SHA", "dirty", "seed", "timestamp"]

    for dataset in sorted(by_dataset):
        out.append("\\begin{table}[htbp]")
        out.append("  \\centering")
        out.append("  \\small")
        out.append(f"  \\caption{{Results for {_escape_latex(dataset)}}}")
        out.append(f"  \\label{{tab:{dataset.lower()}}}")
        out.append(f"  \\begin{{tabular}}{{{col_spec}}}")
        out.append("  \\toprule")
        out.append("    " + " & ".join(_escape_latex(h) for h in header) + " \\\\")
        out.append("  \\midrule")
        for row in by_dataset[dataset]:
            cells = [_escape_latex(row["dataset"]), _escape_latex(row["config"])]
            cells += [row[m] for m in metrics]
            if provenance:
                cells += [row["git_sha"], row["git_dirty"], row["seed"], row["timestamp"]]
            out.append("    " + " & ".join(cells) + " \\\\")
        out.append("  \\bottomrule")
        out.append("  \\end{tabular}")
        out.append("\\end{table}")
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        default="",
        help="comma-separated datasets (default: every folder under results/)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="export every dataset found under results/",
    )
    parser.add_argument(
        "--metrics",
        default=",".join(DEFAULT_METRICS),
        help="comma-separated metrics (default: %(default)s)",
    )
    parser.add_argument(
        "--format",
        choices=["csv", "latex"],
        default="csv",
        help="output format (default: csv)",
    )
    parser.add_argument(
        "--output",
        default="",
        help="write to this file instead of stdout",
    )
    parser.add_argument(
        "--include-provenance",
        action="store_true",
        help="include git SHA, dirty flag, seed and timestamp",
    )
    args = parser.parse_args(argv)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()] if args.datasets else []
    if args.all:
        datasets = []
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()] or DEFAULT_METRICS

    records = collect_records(datasets)
    if not records:
        sys.stderr.write(f"No result records found under {RESULTS_DIR}\n")
        return 1

    if args.format == "csv":
        text = to_csv(records, metrics, args.include_provenance)
    else:
        text = to_latex(records, metrics, args.include_provenance)

    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"wrote {args.output} ({len(records)} record(s))")
    else:
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
