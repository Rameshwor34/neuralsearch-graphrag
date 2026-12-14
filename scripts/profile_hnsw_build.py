"""Profile the C++ HNSW insert path and benchmark the parallel build.

Usage:
  python scripts/profile_hnsw_build.py          # C++ profile: timings and distance counts
  python scripts/profile_hnsw_build.py --real   # same, on the cached SciFact vectors
  python scripts/profile_hnsw_build.py --python # Python core, small build only (time budget)
  python scripts/profile_hnsw_build.py --sweep  # C++ build at 1/2/4/8/all threads, medians + spread
  python scripts/profile_hnsw_build.py --real-sweep  # same, on cached SciFact vectors, 1/8/all
  python scripts/profile_hnsw_build.py --ram    # peak RSS during the all-thread C++ build

All runs use the same fixed synthetic SciFact-like corpus (5183 x 384, seed 42)
so the profiles are comparable, except --real and --real-sweep, which use the
5183 cached bge-small SciFact vectors the benchmark builds. No model weights are
loaded.

The C++ profile binary is built by CMake (`-DNS_BUILD_PROFILE=ON`, target
`hnsw_profile`), so it uses the same MSVC toolchain and flags as the extension.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from neuralsearch.hnsw import get_hnsw_class

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "scifact"
RESULTS.mkdir(parents=True, exist_ok=True)

CPP_BUILD = ROOT / "cpp" / "hnsw" / "build"
CPP_SOURCE = ROOT / "cpp" / "hnsw"
REAL_CORPUS = ROOT / "cache" / "embeddings" / "bge-small-en-v1.5" / "scifact.corpus.npy"

DIM = 384
N = 5183
SEED = 42
M = 32
EF_CONSTRUCTION = 200
THREAD_SETTINGS = (1, 2, 4, 8, 0)  # 0 = all hardware threads
REAL_THREAD_SETTINGS = (1, 8, 0)
REPEATS = 3
REAL_REPEATS = 5
"""SciFact-sized synthetic corpus and the HNSW config used in the README sweep."""


def corpus() -> np.ndarray:
    np.random.seed(SEED)
    return np.random.rand(N, DIM).astype(np.float32)


def python_build_small() -> dict:
    """Python core build timing on a small subset, within a time budget."""
    data = corpus()[:200]
    t0 = time.perf_counter()
    g = get_hnsw_class("python")(
        dim=DIM, M=M, ef_construction=EF_CONSTRUCTION, ef_search=64, seed=SEED
    )
    g.add_batch(data)
    dt = time.perf_counter() - t0
    return {
        "backend": "own-hnsw-python",
        "vectors": len(data),
        "dim": DIM,
        "M": M,
        "ef_construction": EF_CONSTRUCTION,
        "build_time_s": round(dt, 3),
        "note": "small subset (200 vectors) only; full corpus timed out at >295 s",
    }


def build_profile_binary() -> Path:
    """Configure with NS_BUILD_PROFILE=ON and build the standalone binary."""
    cmake = shutil.which("cmake")
    if cmake is None:
        raise RuntimeError("cmake not found; run `python scripts/build_cpp.py` first")
    if not (CPP_BUILD / "CMakeCache.txt").exists():
        raise RuntimeError(
            "C++ HNSW build folder missing; run `python scripts/build_cpp.py` first"
        )
    configure = subprocess.run(
        [
            cmake,
            "-S",
            str(CPP_SOURCE),
            "-B",
            str(CPP_BUILD),
            "-DNS_BUILD_PROFILE=ON",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if configure.returncode != 0:
        print(configure.stdout[-2000:], file=sys.stderr)
        print(configure.stderr[-2000:], file=sys.stderr)
        raise RuntimeError("CMake configure for the profile binary failed")

    build = subprocess.run(
        [
            cmake,
            "--build",
            str(CPP_BUILD),
            "--config",
            "Release",
            "--target",
            "hnsw_profile",
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if build.returncode != 0:
        print(build.stdout[-3000:], file=sys.stderr)
        print(build.stderr[-3000:], file=sys.stderr)
        raise RuntimeError("profile binary build failed")

    candidates = list(CPP_BUILD.rglob("hnsw_profile.exe")) + list(
        CPP_BUILD.rglob("hnsw_profile")
    )
    if not candidates:
        raise RuntimeError("hnsw_profile binary not found after the build")
    return candidates[0]


def _parse_fields(stdout: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in stdout.splitlines():
        if " " in line:
            key, value = line.split(" ", 1)
            fields[key] = value
    return fields


def run_cpp_profile(threads: int = 1, real: bool = False) -> dict:
    """Run the standalone binary: wall time plus distance evaluations from C++."""
    binary = build_profile_binary()
    command = [str(binary), str(threads)]
    corpus_note = "fixed synthetic corpus (5183 x 384, seed 42)"
    if real:
        if not REAL_CORPUS.exists():
            raise RuntimeError(f"missing cached SciFact vectors: {REAL_CORPUS}")
        command.append(str(REAL_CORPUS))
        corpus_note = "cached bge-small SciFact vectors (5183 x 384)"
    proc = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        print(proc.stdout[-2000:], file=sys.stderr)
        print(proc.stderr[-2000:], file=sys.stderr)
        raise RuntimeError("C++ profile binary failed")

    f = _parse_fields(proc.stdout)
    evals = int(f["cpp_distance_evals"])
    build_s = float(f["cpp_build_s"])
    distance_s = float(f["cpp_distance_s"])
    vectors = int(f["cpp_size"])
    phases = {}
    for phase in ("descent", "search", "select", "prune"):
        phase_evals = int(f[f"cpp_evals_{phase}"])
        phases[phase] = {
            "distance_evals": phase_evals,
            "eval_share": round(phase_evals / evals, 3),
            "time_s": round(float(f[f"cpp_s_{phase}"]), 3),
            "time_share": round(float(f[f"cpp_share_s_{phase}"]), 3),
        }
    return {
        "backend": "own-hnsw-cpp",
        "corpus": corpus_note,
        "vectors": vectors,
        "dim": int(f["cpp_dim"]),
        "M": M,
        "ef_construction": EF_CONSTRUCTION,
        "threads": int(f["cpp_threads"]),
        "build_time_s": round(build_s, 3),
        "levels": int(f["cpp_levels"]),
        "links": int(f["cpp_links"]),
        "distance_evals": evals,
        "distance_evals_per_vector": round(evals / vectors, 1),
        "distance_time_s": round(distance_s, 3),
        "distance_share": round(distance_s / build_s, 3),
        "phases": phases,
        "note": (
            "standalone C++ binary, same insert path, no Python overhead; "
            "distance_time_s is rdtsc-cycles sampled on every 64th distance "
            "evaluation, converted with a QPC-calibrated rate; phase counters are "
            "not atomic, so they are only meaningful at 1 thread"
        ),
    }


def recall_at_10(graph: object, data: np.ndarray, queries: np.ndarray, k: int = 10) -> float:
    """Approximate recall@k against exact cosine on a fixed query slice."""
    unit = data / np.linalg.norm(data, axis=1, keepdims=True)
    unit_queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    truth = np.argsort(-(unit @ unit_queries.T), axis=0)[:k].T
    hits = 0
    for row, exact in zip(queries, truth, strict=True):
        ids, _ = graph.search(row, k=k, ef=200)  # type: ignore[attr-defined]
        hits += len(set(ids) & set(exact.tolist()))
    return round(hits / (len(queries) * k), 4)


def sweep_threads() -> dict:
    """Benchmark the C++ build at 1/2/4/8/all threads with medians and spread."""
    data = corpus()
    queries = data[:50]
    rows: list[dict] = []
    for setting in THREAD_SETTINGS:
        times: list[float] = []
        recall = 0.0
        for _ in range(REPEATS):
            g = get_hnsw_class("cpp")(
                dim=DIM,
                M=M,
                ef_construction=EF_CONSTRUCTION,
                ef_search=64,
                seed=SEED,
            )
            g.threads = setting
            t0 = time.perf_counter()
            g.add_batch(data)
            times.append(time.perf_counter() - t0)
            recall = recall_at_10(g, data, queries)
            del g
        rows.append(
            {
                "threads": "all" if setting == 0 else setting,
                "build_time_s_runs": [round(t, 3) for t in times],
                "median_s": round(statistics.median(times), 3),
                "min_s": round(min(times), 3),
                "max_s": round(max(times), 3),
                "spread_s": round(max(times) - min(times), 3),
                "recall_at_10": recall,
            }
        )

    base = rows[0]["median_s"]
    for row in rows:
        row["speedup_vs_1_thread"] = round(base / row["median_s"], 2)

    return {
        "backend": "own-hnsw-cpp",
        "vectors": N,
        "dim": DIM,
        "M": M,
        "ef_construction": EF_CONSTRUCTION,
        "repeats": REPEATS,
        "threads": rows,
        "note": (
            "recall_at_10 is measured on 50 indexed vectors against exact cosine "
            "at ef=200; the corpus is uniform random, so it is a sanity floor, "
            "not a SciFact claim"
        ),
    }


def real_thread_sweep() -> dict:
    """Build on the cached SciFact vectors at 1/8/all threads, interleaved."""
    if not REAL_CORPUS.exists():
        raise RuntimeError(f"missing cached SciFact vectors: {REAL_CORPUS}")
    data = np.load(REAL_CORPUS).astype(np.float32)
    queries = data[:50]
    runs: dict[int, list[dict[str, float | int]]] = {
        setting: [] for setting in REAL_THREAD_SETTINGS
    }
    for _ in range(REAL_REPEATS):
        for setting in REAL_THREAD_SETTINGS:
            graph = get_hnsw_class("cpp")(
                dim=DIM,
                M=M,
                ef_construction=EF_CONSTRUCTION,
                ef_search=64,
                seed=SEED,
            )
            graph.threads = setting
            t0 = time.perf_counter()
            graph.add_batch(data)
            elapsed = time.perf_counter() - t0
            runs[setting].append(
                {
                    "build_s": round(elapsed, 3),
                    "recall_at_10": recall_at_10(graph, data, queries),
                    "links": int(graph.stats()["links"]),
                }
            )
            del graph

    rows: list[dict[str, object]] = []
    for setting in REAL_THREAD_SETTINGS:
        times = [float(run["build_s"]) for run in runs[setting]]
        recalls = [float(run["recall_at_10"]) for run in runs[setting]]
        rows.append(
            {
                "threads": "all" if setting == 0 else setting,
                "build_time_s_runs": times,
                "median_s": round(statistics.median(times), 3),
                "min_s": round(min(times), 3),
                "max_s": round(max(times), 3),
                "spread_s": round(max(times) - min(times), 3),
                "recall_at_10_runs": recalls,
                "recall_at_10_median": round(statistics.median(recalls), 4),
                "links_runs": [int(run["links"]) for run in runs[setting]],
            }
        )

    base = float(rows[0]["median_s"])
    for row in rows:
        row["speedup_vs_1_thread"] = round(base / float(row["median_s"]), 2)

    return {
        "backend": "own-hnsw-cpp",
        "corpus": "cached bge-small SciFact vectors (5183 x 384)",
        "vectors": int(data.shape[0]),
        "dim": int(data.shape[1]),
        "M": M,
        "ef_construction": EF_CONSTRUCTION,
        "repeats": REAL_REPEATS,
        "order": "interleaved 1,8,all per repetition",
        "threads": rows,
        "note": (
            "recall_at_10 is measured on 50 indexed vectors against exact cosine "
            "at ef=200; links are listed because the parallel graph is not "
            "deterministic, while threads=1 must stay at 267,905"
        ),
    }


def peak_ram() -> dict:
    """Peak RSS during the all-thread C++ build, sampled in a background thread."""
    import psutil

    data = corpus()
    proc = psutil.Process()
    before = proc.memory_info().rss
    peak = before
    stop = threading.Event()

    def sample() -> None:
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, proc.memory_info().rss)
            time.sleep(0.01)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    t0 = time.perf_counter()
    g = get_hnsw_class("cpp")(
        dim=DIM,
        M=M,
        ef_construction=EF_CONSTRUCTION,
        ef_search=64,
        seed=SEED,
    )
    g.threads = 0
    g.add_batch(data)
    build_s = time.perf_counter() - t0
    stop.set()
    sampler.join()
    del g
    return {
        "backend": "own-hnsw-cpp",
        "vectors": N,
        "dim": DIM,
        "M": M,
        "ef_construction": EF_CONSTRUCTION,
        "threads": "all",
        "build_time_s": round(build_s, 3),
        "rss_before_mb": round(before / 1e6, 2),
        "rss_peak_mb": round(peak / 1e6, 2),
        "rss_delta_mb": round((peak - before) / 1e6, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", action="store_true")
    parser.add_argument("--real", action="store_true", help="profile on cached SciFact vectors")
    parser.add_argument(
        "--real-sweep",
        action="store_true",
        help="thread sweep on the cached SciFact vectors",
    )
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--ram", action="store_true")
    parser.add_argument("--threads", type=int, default=1, help="threads for the profile run")
    args = parser.parse_args()

    if args.python:
        result = python_build_small()
        path = RESULTS / "hnsw_profile_python.json"
    elif args.sweep:
        result = sweep_threads()
        path = RESULTS / "hnsw_profile_sweep.json"
    elif args.real_sweep:
        result = real_thread_sweep()
        path = RESULTS / "hnsw_profile_real_threads.json"
    elif args.ram:
        result = peak_ram()
        path = RESULTS / "hnsw_profile_ram.json"
    else:
        result = run_cpp_profile(args.threads, real=args.real)
        path = RESULTS / ("hnsw_profile_real.json" if args.real else "hnsw_profile_cpp.json")

    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
