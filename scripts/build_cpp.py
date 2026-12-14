"""Build the C++ HNSW core with CMake + pybind11.

The extension is optional: without a compiler the project still runs with the
pure-Python HNSW, and the benchmark records ``own-hnsw-python`` in the tables.

Usage:
    python scripts/build_cpp.py            # configure + build + report
    python scripts/build_cpp.py --clean    # wipe the build folder first
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "cpp" / "hnsw"
BUILD = SOURCE / "build"
TARGET = ROOT / "src" / "neuralsearch"


def run(command: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(command))
    return subprocess.run(command, capture_output=True, text=True, check=check)


def find_pybind11() -> str:
    out = subprocess.run(
        [sys.executable, "-m", "pybind11", "--cmakedir"], capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--cmake", default=None, help="path to the cmake executable")
    args = parser.parse_args()

    cmake = args.cmake or shutil.which("cmake")
    if cmake is None:
        print(
            "cmake not found. Install it with `pip install cmake` "
            "or `winget install Kitware.CMake`."
        )
        return 2

    if args.clean and BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir(parents=True, exist_ok=True)

    configure = [
        cmake,
        "-S",
        str(SOURCE),
        "-B",
        str(BUILD),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-Dpybind11_DIR={find_pybind11()}",
        f"-DPython_EXECUTABLE={sys.executable}",
    ]
    result = run(configure, check=False)
    if result.returncode != 0:
        print(result.stdout[-4000:])
        print(result.stderr[-4000:])
        print("CMake configure failed; the pure-Python HNSW stays in use.")
        return result.returncode

    build = run([cmake, "--build", str(BUILD), "--config", "Release", "-j"], check=False)
    if build.returncode != 0:
        print(build.stdout[-4000:])
        print(build.stderr[-4000:])
        print("Build failed; the pure-Python HNSW stays in use.")
        return build.returncode

    produced = list(BUILD.rglob("_hnsw_cpp*.pyd")) + list(BUILD.rglob("_hnsw_cpp*.so"))
    for path in produced:
        if path.parent != TARGET:
            shutil.copy2(path, TARGET / path.name)
            print(f"copied {path.name} -> {TARGET}")

    # CMake writes the module straight into the package directory, so checking
    # BUILD alone reported failure after a successful build.
    installed = list(TARGET.glob("_hnsw_cpp*.pyd")) + list(TARGET.glob("_hnsw_cpp*.so"))
    probe = "from neuralsearch.hnsw import available_backends; print(available_backends())"
    check = subprocess.run(
        [sys.executable, "-c", probe],
        text=True,
        capture_output=True,
    )
    print(check.stdout.strip() or check.stderr.strip())
    return 0 if installed and "cpp" in check.stdout else 1


if __name__ == "__main__":
    raise SystemExit(main())
