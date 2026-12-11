"""Project paths, seeding and run provenance.

Every benchmark result must be reproducible: the same seed, the same data and a
record of the machine and code revision that produced it. This module holds the
canonical paths and the small helpers used to capture that provenance.
"""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


DATA_DIR = _env_path("NEURALSEARCH_DATA", PROJECT_ROOT / "data")
CACHE_DIR = _env_path("NEURALSEARCH_CACHE", PROJECT_ROOT / "cache")
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_SEED = 42


def ensure_dirs() -> None:
    """Create the data, cache and results directories if missing."""
    for path in (DATA_DIR, CACHE_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed every RNG we use so runs are repeatable where the stack allows it."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        pass
    try:
        import torch

        # On this CPU the default thread count oversubscribes under load.
        torch.set_num_threads(min(16, os.cpu_count() or 8))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - torch is optional
        pass


def git_sha(short: bool = False) -> str:
    """Return the current git revision, or ``unknown`` outside a checkout."""
    cmd = ["git", "rev-parse"]
    cmd.append("--short" if short else "HEAD")
    try:
        out = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def git_dirty() -> bool:
    """True when the working tree has uncommitted changes."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return bool(out.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def hardware_info() -> dict[str, Any]:
    """Collect the hardware facts that matter for the benchmark tables."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except ImportError:
        info["torch"] = None
    return info


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON with stable formatting so diffs stay readable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data
