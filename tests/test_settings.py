"""The settings list: parsing, validation, and keeping code, docs and .env.example in step."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from neuralsearch import __version__
from neuralsearch import settings as cfg
from neuralsearch.settings import SettingsError

ROOT = Path(__file__).resolve().parents[1]


def env(**values: str) -> dict[str, str]:
    return {f"NEURALSEARCH_{k}": v for k, v in values.items()}


# ------------------------------------------------------------------ drift
def test_every_variable_the_code_reads_is_registered():
    used = set()
    for path in (ROOT / "src" / "neuralsearch").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        used |= set(re.findall(r"NEURALSEARCH_[A-Z0-9_]+[A-Z0-9]", text))
    missing = sorted(used - set(cfg.BY_NAME))
    assert not missing, f"read in code but not in neuralsearch.settings: {missing}"


def test_env_example_is_generated_from_the_list():
    expected = cfg.render_env_example()
    actual = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert actual == expected, (
        "regenerate: python -m neuralsearch.settings --env-example > .env.example"
    )


def test_readme_documents_every_setting():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    missing = [s.name for s in cfg.SETTINGS if s.name not in readme]
    assert not missing, f"not in the README settings table: {missing}"


def test_dense_index_choices_match_the_registry():
    from neuralsearch.dense.backends import INDEX_REGISTRY

    assert set(cfg.DENSE_INDEXES) == {"auto", *INDEX_REGISTRY}


def test_modes_match_the_service():
    pytest.importorskip("fastapi")
    from neuralsearch.api.service import MODES

    assert cfg.MODES == MODES


def test_version_has_one_source():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    project = text.split("[project]", 1)[1].split("\n[", 1)[0]
    assert not re.search(r"(?m)^version\s*=", project), "set the version in __init__.py only"
    assert re.search(r'(?m)^dynamic\s*=\s*\["version"\]', project)
    assert 'version = { attr = "neuralsearch.__version__" }' in text
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)


def test_api_reports_the_package_version():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from neuralsearch.api.main import create_app

    app = create_app(bootstrap=False)
    assert app.version == __version__
    assert TestClient(app).get("/health").json()["version"] == __version__


# ---------------------------------------------------------------- parsing
def test_defaults_parse():
    assert cfg.value("NEURALSEARCH_HNSW_M", {}) == 32
    assert cfg.value("NEURALSEARCH_REQUEST_TIMEOUT_S", {}) == 30.0
    assert cfg.value("NEURALSEARCH_DOCUMENT_API", {}) is True
    assert cfg.value("NEURALSEARCH_OPEN_WRITES", {}) is False
    assert cfg.value("NEURALSEARCH_REQUIRED_MODES", {}) == ("bm25", "dense", "hybrid")
    assert cfg.value("NEURALSEARCH_RATE_LIMIT", {}) is None
    assert cfg.validate({}) == []


@pytest.mark.parametrize("raw", ["1", "true", "YES", " on "])
def test_true_values(raw):
    assert cfg.value("NEURALSEARCH_OPEN_WRITES", env(OPEN_WRITES=raw)) is True


@pytest.mark.parametrize("raw", ["0", "false", "No", "off"])
def test_false_values(raw):
    assert cfg.value("NEURALSEARCH_DOCUMENT_API", env(DOCUMENT_API=raw)) is False


def test_an_empty_value_means_the_default():
    assert cfg.value("NEURALSEARCH_HNSW_EF", env(HNSW_EF="")) == 80
    assert cfg.value("NEURALSEARCH_DOCUMENT_API", env(DOCUMENT_API=" ")) is True


@pytest.mark.parametrize(
    ("name", "raw", "message"),
    [
        ("OPEN_WRITES", "maybe", "1/0, true/false"),
        ("HNSW_M", "thirty", "must be an integer"),
        ("HNSW_M", "1", "at least 2"),
        ("REQUEST_TIMEOUT_S", "soon", "must be a number"),
        ("MAX_CONCURRENCY", "0", "at least 1"),
        ("DENSE_INDEX", "annoy", "must be one of"),
        ("LOG_FORMAT", "xml", "must be one of"),
        ("REQUIRED_MODES", "bm25,nosuchmode", "unknown mode"),
        ("RATE_LIMIT", "10/fortnight", "60/minute"),
        ("RATE_LIMIT", "0/minute", "positive count"),
        ("OLLAMA_HOST", "ollama:11434", "http://"),
        ("API_KEYS_FILE", "/nonexistent/keys", "no readable file"),
    ],
)
def test_bad_values_name_the_variable(name, raw, message):
    with pytest.raises(SettingsError, match=message) as info:
        cfg.value(f"NEURALSEARCH_{name}", env(**{name: raw}))
    assert f"NEURALSEARCH_{name}" in str(info.value)


def test_choices_ignore_case():
    assert cfg.value("NEURALSEARCH_LOG_LEVEL", env(LOG_LEVEL="debug")) == "DEBUG"
    assert cfg.value("NEURALSEARCH_DENSE_INDEX", env(DENSE_INDEX="OWN-HNSW")) == "own-hnsw"


def test_rates():
    assert cfg.parse_rate("60/minute") == (60, 60.0)
    assert cfg.parse_rate("5/s") == (5, 1.0)
    assert cfg.parse_rate("1000/hours") == (1000, 3600.0)


def test_required_modes_none_and_duplicates():
    assert cfg.value("NEURALSEARCH_REQUIRED_MODES", env(REQUIRED_MODES="none")) == ()
    assert cfg.value("NEURALSEARCH_REQUIRED_MODES", env(REQUIRED_MODES="bm25, bm25,graph")) == (
        "bm25",
        "graph",
    )


def test_unregistered_names_are_refused_in_code():
    with pytest.raises(KeyError, match="not a registered setting"):
        cfg.value("NEURALSEARCH_NOPE", {})


# ------------------------------------------------------------- validation
def test_validate_reports_every_problem_at_once():
    problems = cfg.validate(env(HNSW_M="x", RATE_LIMIT="lots", LOG_FORMAT="xml"))
    assert len(problems) == 3
    with pytest.raises(SettingsError) as info:
        cfg.check(env(HNSW_M="x", RATE_LIMIT="lots"))
    assert "NEURALSEARCH_HNSW_M" in str(info.value) and "NEURALSEARCH_RATE_LIMIT" in str(info.value)


def test_overlap_must_be_smaller_than_the_passage():
    problems = cfg.validate(env(CHUNK_WORDS="100", CHUNK_OVERLAP="100"))
    assert problems == ["NEURALSEARCH_CHUNK_OVERLAP must be smaller than NEURALSEARCH_CHUNK_WORDS"]


def test_typos_are_warned_with_a_suggestion():
    notes = cfg.unknown(env(MODELL="x", HNSW_M="16"))
    assert notes == [
        "NEURALSEARCH_MODELL is not a setting this version reads (did you mean NEURALSEARCH_MODEL?)"
    ]
    assert cfg.validate(env(MODELL="x")) == []  # a warning, not a failure


def test_effective_hides_secrets():
    shown = cfg.effective(env(API_KEYS="s3cret", ADMIN_KEYS="", HNSW_M="16"))
    assert shown["NEURALSEARCH_API_KEYS"] == "***"
    assert shown["NEURALSEARCH_ADMIN_KEYS"] == ""
    assert shown["NEURALSEARCH_HNSW_M"] == "16"


def test_ollama_host_precedence():
    assert cfg.ollama_host({}) == cfg.DEFAULT_OLLAMA_HOST
    assert cfg.ollama_host({"OLLAMA_HOST": "gpu-box:11434"}) == "http://gpu-box:11434"
    both = {"OLLAMA_HOST": "gpu-box:11434", **env(OLLAMA_HOST="https://llm.internal/")}
    assert cfg.ollama_host(both) == "https://llm.internal"


def test_ollama_client_uses_the_settings(monkeypatch):
    from neuralsearch.rag.answer import OllamaClient

    monkeypatch.setenv("NEURALSEARCH_OLLAMA_HOST", "http://ollama:11434")
    monkeypatch.setenv("NEURALSEARCH_OLLAMA_MODEL", "qwen2.5")
    client = OllamaClient()
    assert (client.host, client.model, client.timeout) == ("http://ollama:11434", "qwen2.5", 60.0)
    assert OllamaClient(model="m", host="http://x/").host == "http://x"


def test_cli(capsys, monkeypatch):
    for name in list(cfg.BY_NAME):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NEURALSEARCH_API_KEYS", "s3cret")
    assert cfg.main([]) == 0
    out = capsys.readouterr().out
    assert "s3cret" not in out and "NEURALSEARCH_API_KEYS" in out
    monkeypatch.setenv("NEURALSEARCH_HNSW_M", "x")
    assert cfg.main([]) == 1
    assert "error: NEURALSEARCH_HNSW_M" in capsys.readouterr().err
    assert cfg.main(["--env-example"]) == 0
    assert capsys.readouterr().out == cfg.render_env_example()


def test_a_bad_setting_fails_the_start_with_every_reason(monkeypatch):
    pytest.importorskip("fastapi")
    from neuralsearch.api import bootstrap

    monkeypatch.setenv("NEURALSEARCH_HNSW_M", "x")
    monkeypatch.setenv("NEURALSEARCH_LOG_LEVEL", "loud")
    with pytest.raises(SettingsError) as info:
        bootstrap.build_service(dataset="never-loaded")
    assert "NEURALSEARCH_HNSW_M" in str(info.value) and "NEURALSEARCH_LOG_LEVEL" in str(info.value)


def test_readiness_names_the_bad_settings(monkeypatch):
    pytest.importorskip("fastapi")
    import time

    from fastapi.testclient import TestClient

    from neuralsearch.api import bootstrap
    from neuralsearch.api.main import create_app
    from neuralsearch.api.security import SecuritySettings

    monkeypatch.setenv("NEURALSEARCH_HNSW_EF", "fast")
    monkeypatch.setenv("NEURALSEARCH_MAX_CONCURRENCY", "0")
    app = create_app(
        bootstrap=False,
        builder=lambda: bootstrap.build_service(dataset="never-loaded"),
        security=SecuritySettings(),
    )
    with TestClient(app) as client:
        for _ in range(200):
            body = client.get("/health/ready").json()
            if body["status"] != "starting":
                break
            time.sleep(0.01)
    assert body["status"] == "failed"
    assert body["error"].startswith("invalid settings: ")
    assert "NEURALSEARCH_HNSW_EF must be an integer" in body["error"]
    assert "NEURALSEARCH_MAX_CONCURRENCY must be at least 1" in body["error"]
