"""Experiment registry: versioned, reproducible retrieval experiments.

An experiment groups related benchmark runs under one name with a captured
configuration, so a result can be traced back to the exact settings, seed and
code revision that produced it. Experiments live under
``results/experiments/<name>/``:

* ``experiment.json`` -- name, version, created, status, config, notes and the
  result paths it covers
* ``results/`` -- one JSON record per run (copies of the records written by
  :func:`neuralsearch.retrieval.save_record`)

Every result record already carries ``git_sha``, ``git_dirty``, seed, hardware
and timestamp (see :mod:`neuralsearch.retrieval`); the registry adds the
grouping and the versioned config so nothing is lost when a paper's numbers are
revisited months later.

CLI::

    python -m neuralsearch.experiment list
    python -m neuralsearch.experiment create scifact-hybrid
        --set MODEL=bge-base-en-v1.5 --set HYBRID_DENSE_WEIGHT=0.7
        --notes "weighted fusion sweep"
    python -m neuralsearch.experiment show scifact-hybrid
    python -m neuralsearch.experiment add scifact-hybrid results/scifact/hybrid-rrf.json
    python -m neuralsearch.experiment config scifact-hybrid
"""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from neuralsearch.config import DEFAULT_SEED, RESULTS_DIR, git_dirty, git_sha, hardware_info

#: Settings worth capturing in an experiment config, by environment name.
CAPTURED_SETTINGS = (
    "MODEL",
    "MODEL_REVISION",
    "DEVICE",
    "DENSE_INDEX",
    "TOKENIZER",
    "HYBRID_FUSION",
    "HYBRID_DENSE_WEIGHT",
    "HNSW_M",
    "HNSW_EF_CONSTRUCTION",
    "HNSW_EF",
    "CHUNK_WORDS",
    "CHUNK_OVERLAP",
    "GRAPH_EXTRACTOR",
    "ANSWER_MATCH",
    "MIN_FAITHFULNESS",
)


@dataclass
class Experiment:
    """One named, versioned experiment and the results it covers."""

    name: str
    version: int
    created: str
    status: str  # "open" | "closed"
    config: dict[str, Any]
    notes: str
    results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Experiment:
        return cls(
            name=data["name"],
            version=data["version"],
            created=data["created"],
            status=data["status"],
            config=data["config"],
            notes=data.get("notes", ""),
            results=data.get("results", []),
        )


class ExperimentRegistry:
    """Holds experiments under ``results/experiments/``."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or RESULTS_DIR) / "experiments"
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        return self.root / name / "experiment.json"

    def _dir(self, name: str) -> Path:
        return self.root / name

    def names(self) -> list[str]:
        """Every experiment name, newest first."""
        if not self.root.exists():
            return []
        return sorted(
            [
                p.name
                for p in self.root.iterdir()
                if p.is_dir() and (p / "experiment.json").exists()
            ],
            key=lambda n: self._dir(n).stat().st_mtime,
            reverse=True,
        )

    def get(self, name: str) -> Experiment:
        path = self._path(name)
        if not path.exists():
            raise KeyError(f"experiment {name!r} not found; known: {self.names()}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return Experiment.from_dict(data)

    def create(
        self,
        name: str,
        config: dict[str, Any] | None = None,
        notes: str = "",
        *,
        capture_settings: bool = True,
    ) -> Experiment:
        """Create (or reopen, version-bumped) an experiment.

        ``config`` is the versioned configuration. When ``capture_settings`` the
        registered :mod:`neuralsearch.settings` values that affect retrieval are
        merged in, plus git SHA, dirty flag, seed and hardware.
        """
        merged: dict[str, Any] = dict(config or {})
        if capture_settings:
            from neuralsearch import settings as cfg

            for setting in CAPTURED_SETTINGS:
                try:
                    merged[setting] = cfg.value(f"NEURALSEARCH_{setting}")
                except Exception:  # pragma: no cover - best effort capture
                    pass
            merged["git_sha"] = git_sha()
            merged["git_dirty"] = git_dirty()
            merged["seed"] = DEFAULT_SEED
            merged["hardware"] = hardware_info()
        merged["name"] = name
        merged["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

        path = self._path(name)
        if path.exists():
            previous = self.get(name)
            version = previous.version + 1
            status = "open"
        else:
            version = 1
            status = "open"
        experiment = Experiment(
            name=name,
            version=version,
            created=merged["created"],
            status=status,
            config=merged,
            notes=notes,
        )
        exp_dir = self._dir(name)
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "results").mkdir(exist_ok=True)
        path.write_text(json.dumps(experiment.to_dict(), indent=2) + "\n", encoding="utf-8")
        return experiment

    def add_result(
        self, name: str, record: dict[str, Any], source_path: Path | None = None
    ) -> None:
        """File one result record under the experiment and record its path."""
        experiment = self.get(name)
        exp_dir = self._dir(name)
        results_dir = exp_dir / "results"
        results_dir.mkdir(exist_ok=True)
        config = str(record.get("config", "result"))
        dataset = str(record.get("dataset", "unknown"))
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in config)
        dest = results_dir / f"{dataset}-{safe}.json"
        if source_path is not None and source_path.exists():
            shutil.copy2(source_path, dest)
        else:
            dest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        entry = {
            "config": config,
            "dataset": dataset,
            "path": str(dest),
            "metrics": record.get("metrics", {}),
            "provenance": record.get("provenance", {}),
        }
        experiment.results.append(entry)
        self._save(experiment)

    def close(self, name: str) -> Experiment:
        experiment = self.get(name)
        experiment.status = "closed"
        self._save(experiment)
        return experiment

    def _save(self, experiment: Experiment) -> None:
        path = self._path(experiment.name)
        path.write_text(json.dumps(experiment.to_dict(), indent=2) + "\n", encoding="utf-8")


def _parse_set(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--set needs KEY=VALUE, got {item!r}")
        key, _, value = item.partition("=")
        out[key.strip()] = value
    return out


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        sys.stderr.write(
            "usage: python -m neuralsearch.experiment {list|create|show|add|config|close} ...\n"
        )
        return 2
    registry = ExperimentRegistry()
    command = args[0]
    rest = args[1:]

    if command == "list":
        for name in registry.names():
            exp = registry.get(name)
            print(
                f"{exp.name:<28} v{exp.version} {exp.status:<7} "
                f"{exp.created[:10]}  {len(exp.results)} result(s)"
            )
        return 0

    if command == "show":
        if not rest:
            sys.stderr.write("usage: python -m neuralsearch.experiment show <name>\n")
            return 2
        exp = registry.get(rest[0])
        print(json.dumps(exp.to_dict(), indent=2))
        return 0

    if command == "config":
        if not rest:
            sys.stderr.write("usage: python -m neuralsearch.experiment config <name>\n")
            return 2
        exp = registry.get(rest[0])
        print(json.dumps(exp.config, indent=2))
        return 0

    if command == "create":
        if not rest:
            sys.stderr.write(
                "usage: python -m neuralsearch.experiment create <name> "
                "[--set KEY=VALUE]... [--notes TEXT]\n"
            )
            return 2
        name = rest[0]
        config: dict[str, str] = {}
        notes = ""
        i = 1
        while i < len(rest):
            if rest[i] == "--set" and i + 1 < len(rest):
                config.update(_parse_set([rest[i + 1]]))
                i += 2
            elif rest[i] == "--notes" and i + 1 < len(rest):
                notes = rest[i + 1]
                i += 2
            else:
                sys.stderr.write(f"unknown argument {rest[i]!r}\n")
                return 2
        exp = registry.create(name, config=config, notes=notes)
        print(f"experiment {exp.name} v{exp.version} created ({exp.status})")
        return 0

    if command == "add":
        if len(rest) < 2:
            sys.stderr.write(
                "usage: python -m neuralsearch.experiment add <name> <results_json>\n"
            )
            return 2
        exp = registry.get(rest[0])
        record = json.loads(Path(rest[1]).read_text(encoding="utf-8"))
        registry.add_result(exp.name, record, source_path=Path(rest[1]))
        print(f"added {rest[1]} to experiment {exp.name}")
        return 0

    if command == "close":
        if not rest:
            sys.stderr.write("usage: python -m neuralsearch.experiment close <name>\n")
            return 2
        registry.close(rest[0])
        print(f"experiment {rest[0]} closed")
        return 0

    sys.stderr.write(f"unknown command {command!r}\n")
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
