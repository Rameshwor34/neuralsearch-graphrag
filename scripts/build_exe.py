"""Build the standalone ``hnsw_profile`` binary used by profile_hnsw_build.py."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "cpp" / "hnsw"
BUILD = ROOT / "cpp" / "hnsw" / "build"


def main() -> int:
    cmake = shutil.which("cmake")
    if cmake is None:
        print("cmake not found. Install it with `pip install cmake` or your package manager.")
        return 2
    exe = [cmake, "-S", str(SRC), "-B", str(BUILD), "-DNS_BUILD_PROFILE=ON"]
    r = subprocess.run(exe, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        print(r.stdout[-2000:], file=sys.stderr)
        print(r.stderr[-2000:], file=sys.stderr)
        return 1
    exe = [cmake, "--build", str(BUILD), "--config", "Release", "--target", "hnsw_profile"]
    r = subprocess.run(exe, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(r.stdout[-2000:], file=sys.stderr)
        print(r.stderr[-2000:], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
