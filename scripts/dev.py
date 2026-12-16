"""One task runner for Linux, macOS and Windows.

Every command uses the project virtualenv (``.venv``) when it exists and the
interpreter running this script otherwise, so the same lines work in bash,
zsh, PowerShell and cmd. The Makefile and the shell scripts call this file.

Usage:
    python scripts/dev.py install                  # .venv + dev,dense,rerank,graph,api,ingest
    python scripts/dev.py install --extras api,test
    python scripts/dev.py install --torch-index https://download.pytorch.org/whl/cu128
    python scripts/dev.py check                    # lint, format, types, tests (what CI runs)
    python scripts/dev.py test -- tests/test_rag.py
    python scripts/dev.py benchmark                # benchmark, then tables and plots
    python scripts/dev.py api --port 8000
    python scripts/dev.py cpp                      # build the C++ HNSW core
    python scripts/dev.py clean
Add ``--dry-run`` before the command to print what would run.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXTRAS = "dev,dense,rerank,graph,api,ingest"
LINT_PATHS = ["src", "tests", "benchmarks", "scripts"]
CACHE_DIRS = [
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
    "cpp/hnsw/build",
]


def venv_python(venv: Path, platform: str = sys.platform) -> Path:
    """Path of the interpreter inside ``venv`` on ``platform``."""
    if platform.startswith("win"):
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def project_python(root: Path = ROOT, platform: str = sys.platform) -> str:
    """The virtualenv's interpreter when it exists, else this one."""
    candidate = venv_python(root / ".venv", platform)
    return str(candidate) if candidate.exists() else sys.executable


def install_commands(
    python: str,
    venv: Path,
    extras: str,
    torch_index: str | None = None,
    platform: str = sys.platform,
) -> list[list[str]]:
    """Commands that create ``venv`` (if needed) and install the package."""
    commands: list[list[str]] = []
    if not venv_python(venv, platform).exists():
        commands.append([python, "-m", "venv", str(venv)])
    py = str(venv_python(venv, platform))
    commands.append([py, "-m", "pip", "install", "-U", "pip", "setuptools", "wheel"])
    if torch_index:
        commands.append([py, "-m", "pip", "install", "torch", "--index-url", torch_index])
    target = f".[{extras}]" if extras else "."
    commands.append([py, "-m", "pip", "install", "-e", target])
    return commands


def check_commands(python: str, coverage: bool = False) -> list[list[str]]:
    """The same checks as the CI test job."""
    pytest = [python, "-m", "pytest", "-rs"]
    if coverage:
        pytest += ["--cov=neuralsearch", "--cov-report=term-missing"]
    return [
        [python, "-m", "ruff", "check", *LINT_PATHS],
        [python, "-m", "ruff", "format", "--check", *LINT_PATHS],
        [python, "-m", "mypy", "src"],
        pytest,
    ]


def clean(root: Path = ROOT) -> list[Path]:
    """Remove caches and build output; return what was removed."""
    removed = []
    for name in CACHE_DIRS:
        path = root / name
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
            removed.append(path)
    for path in root.rglob("__pycache__"):
        if ".venv" in path.parts:
            continue
        shutil.rmtree(path, ignore_errors=True)
        removed.append(path)
    return removed


def run_all(commands: Sequence[Sequence[str]], dry_run: bool) -> int:
    for command in commands:
        print("+", " ".join(command), flush=True)
        if dry_run:
            continue
        code = subprocess.call(list(command), cwd=ROOT)
        if code != 0:
            return code
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dry-run", action="store_true", help="print commands only")
    sub = parser.add_subparsers(dest="command", required=True)

    install = sub.add_parser("install", help="create .venv and install the package")
    install.add_argument("--extras", default=DEFAULT_EXTRAS, help="comma-separated extras")
    install.add_argument("--torch-index", default=None, help="PyTorch wheel index (GPU builds)")
    install.add_argument("--venv", default=str(ROOT / ".venv"), help="virtualenv folder")

    check = sub.add_parser("check", help="lint, format check, mypy and pytest")
    check.add_argument("--coverage", action="store_true", help="enforce the coverage gate")

    sub.add_parser("lint", help="ruff check")
    sub.add_parser("format", help="ruff format (rewrites files)")
    sub.add_parser("typecheck", help="mypy over src/")
    test = sub.add_parser("test", help="pytest; extra arguments go after --")
    test.add_argument("pytest_args", nargs=argparse.REMAINDER)
    sub.add_parser("benchmark", help="benchmark from cache, then tables and plots")
    api = sub.add_parser("api", help="serve the API and demo UI")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", default="8000")
    sub.add_parser("cpp", help="build the C++ HNSW core")
    sub.add_parser("clean", help="remove caches and build output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    python = project_python()

    if args.command == "install":
        commands = install_commands(sys.executable, Path(args.venv), args.extras, args.torch_index)
    elif args.command == "check":
        commands = check_commands(python, coverage=args.coverage)
    elif args.command == "lint":
        commands = [[python, "-m", "ruff", "check", *LINT_PATHS]]
    elif args.command == "format":
        commands = [[python, "-m", "ruff", "format", *LINT_PATHS]]
    elif args.command == "typecheck":
        commands = [[python, "-m", "mypy", "src"]]
    elif args.command == "test":
        extra = [a for a in args.pytest_args if a != "--"]
        commands = [[python, "-m", "pytest", *extra]]
    elif args.command == "benchmark":
        commands = [
            [python, "benchmarks/run_benchmark.py", "--all"],
            [python, "benchmarks/report.py"],
        ]
    elif args.command == "api":
        app = "neuralsearch.api.main:app"
        commands = [[python, "-m", "uvicorn", app, "--host", args.host, "--port", args.port]]
    elif args.command == "cpp":
        commands = [[python, "scripts/build_cpp.py"]]
    else:  # clean
        if args.dry_run:
            print("would remove:", ", ".join(CACHE_DIRS), "and __pycache__ folders")
            return 0
        for path in clean():
            print("removed", path.relative_to(ROOT))
        return 0
    return run_all(commands, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
