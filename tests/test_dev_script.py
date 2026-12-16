"""The cross-platform task runner in scripts/dev.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dev.py"
spec = importlib.util.spec_from_file_location("dev_script", SCRIPT)
assert spec and spec.loader
dev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev)


@pytest.mark.parametrize(
    ("platform", "parts"),
    [
        ("win32", ("Scripts", "python.exe")),
        ("linux", ("bin", "python")),
        ("darwin", ("bin", "python")),
    ],
)
def test_venv_python_per_platform(tmp_path, platform, parts):
    assert dev.venv_python(tmp_path, platform) == tmp_path.joinpath(*parts)


def test_project_python_prefers_the_venv(tmp_path):
    assert dev.project_python(tmp_path, "linux") == sys.executable
    interpreter = tmp_path / ".venv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    assert dev.project_python(tmp_path, "linux") == str(interpreter)


def test_install_creates_the_venv_then_installs_extras(tmp_path):
    venv = tmp_path / ".venv"
    commands = dev.install_commands("python3", venv, "api,test", platform="linux")
    py = str(venv / "bin" / "python")
    assert commands[0] == ["python3", "-m", "venv", str(venv)]
    assert commands[-1] == [py, "-m", "pip", "install", "-e", ".[api,test]"]
    assert not any("torch" in c for c in commands)


def test_install_reuses_an_existing_venv_and_takes_a_torch_index(tmp_path):
    venv = tmp_path / ".venv"
    (venv / "Scripts").mkdir(parents=True)
    (venv / "Scripts" / "python.exe").touch()
    index = "https://download.pytorch.org/whl/cu128"
    commands = dev.install_commands("python", venv, "", torch_index=index, platform="win32")
    py = str(venv / "Scripts" / "python.exe")
    assert all(c[0] == py for c in commands)
    assert [py, "-m", "pip", "install", "torch", "--index-url", index] in commands
    assert commands[-1][-1] == "."


def test_check_matches_the_ci_steps():
    commands = dev.check_commands("py", coverage=True)
    assert [c[2:4] for c in commands] == [
        ["ruff", "check"],
        ["ruff", "format"],
        ["mypy", "src"],
        ["pytest", "-rs"],
    ]
    assert "scripts" in commands[0]
    assert "--cov=neuralsearch" in commands[-1]
    assert "--cov=neuralsearch" not in dev.check_commands("py")[-1]


def test_clean_removes_caches_but_not_the_venv(tmp_path):
    for name in (".pytest_cache", "cpp/hnsw/build", "src/pkg/__pycache__", ".venv/lib/__pycache__"):
        (tmp_path / name).mkdir(parents=True)
    removed = dev.clean(tmp_path)
    assert tmp_path / ".pytest_cache" in removed
    assert not (tmp_path / "cpp" / "hnsw" / "build").exists()
    assert not (tmp_path / "src" / "pkg" / "__pycache__").exists()
    assert (tmp_path / ".venv" / "lib" / "__pycache__").exists()


def test_dry_run_prints_and_runs_nothing(capsys):
    assert dev.main(["--dry-run", "test", "--", "tests/test_rag.py", "-q"]) == 0
    out = capsys.readouterr().out
    assert "-m pytest tests/test_rag.py -q" in out
    assert dev.main(["--dry-run", "api", "--port", "9000"]) == 0
    assert "--port 9000" in capsys.readouterr().out
