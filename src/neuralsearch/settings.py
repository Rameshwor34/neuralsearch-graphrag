"""Every environment variable the service reads, in one checked list.

Each setting has a name, a default, a type and one line of help. Code reads a
setting with :func:`value`, which parses and checks it, so a bad value fails
with the variable's name instead of a bare ``int()`` error. :func:`validate`
checks the whole environment at once and reports every problem together; the
API runs it before it starts. ``.env.example`` is generated from this list
(``python -m neuralsearch.settings --env-example``) and a test keeps it, the
README and the code in step.

``python -m neuralsearch.settings`` prints the effective configuration with
secrets hidden and exits 1 when anything is wrong.
"""

from __future__ import annotations

import difflib
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Modes the API can serve (kept here so this module imports nothing heavy).
MODES = ("bm25", "colbert", "dense", "hybrid", "rerank", "graph", "router", "splade")
#: Dense indexes the API can build; a test checks this against the registry.
DENSE_INDEXES = ("auto", "flat", "own-hnsw", "hnswlib", "faiss-flat", "faiss-hnsw")
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"", "0", "false", "no", "off"}
_PERIODS = {"second": 1.0, "sec": 1.0, "s": 1.0, "minute": 60.0, "min": 60.0, "m": 60.0}
_PERIODS |= {"hour": 3600.0, "h": 3600.0, "day": 86400.0, "d": 86400.0}


class SettingsError(ValueError):
    """One or more settings are invalid; the message lists each one."""

    def __init__(self, message: str, problems: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.problems = list(problems) or [message]


@dataclass(frozen=True)
class Setting:
    name: str
    default: str
    kind: str  # str, int, float, bool, choice, rate, modes, file, url
    help: str
    group: str
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()
    secret: bool = False
    example: str = ""  # shown commented-out in .env.example when the default is empty


def _s(name: str, default: str, kind: str, help: str, group: str, **kw: Any) -> Setting:
    return Setting(f"NEURALSEARCH_{name}", default, kind, help, group, **kw)


SETTINGS: tuple[Setting, ...] = (
    # --- what to serve
    _s(
        "CORPUS",
        "",
        "str",
        "folder or file of your own documents; overrides DATASET",
        "corpus",
        example="/app/corpus",
    ),
    _s("CORPUS_NAME", "", "str", "label for the corpus in /health and cache names", "corpus"),
    _s(
        "COLLECTIONS",
        "",
        "str",
        "folder whose subfolders and files are served as extra named collections",
        "corpus",
        example="/app/collections",
    ),
    _s("CHUNK_WORDS", "300", "int", "words per passage for long documents", "corpus", minimum=20),
    _s("CHUNK_OVERLAP", "50", "int", "words shared by neighbouring passages", "corpus", minimum=0),
    _s("DATASET", "scifact", "str", "BEIR benchmark to load when no corpus is set", "corpus"),
    _s("DATA", "", "str", "where datasets are kept (default ./data)", "corpus"),
    _s(
        "CACHE",
        "",
        "str",
        "where embeddings, graphs and indexes are kept (default ./cache)",
        "corpus",
    ),
    # --- models and indexes
    _s("MODEL", "bge-small-en-v1.5", "str", "dense encoder", "models"),
    _s(
        "MODEL_REVISION",
        "",
        "str",
        "Hugging Face commit, tag or branch for the dense encoder (empty: the pinned commit)",
        "models",
    ),
    _s(
        "RERANK_MODEL",
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "str",
        "cross-encoder for rerank mode; BAAI/bge-reranker-base ranks better but is far"
        " slower on CPU",
        "models",
    ),
    _s(
        "RERANK_INT8",
        "off",
        "bool",
        "int8 linear layers in the reranker on CPU; cut bge-reranker-base from 27.5 s to "
        "11.2 s per query on SciFact with no loss in nDCG@10",
        "models",
    ),
    _s(
        "DEVICE",
        "auto",
        "choice",
        "where models run",
        "models",
        choices=("auto", "cpu", "cuda", "mps"),
    ),
    _s(
        "DENSE_INDEX",
        "auto",
        "choice",
        "auto: exact below 50k passages, C++ HNSW above; or a fixed index",
        "models",
        choices=DENSE_INDEXES,
    ),
    _s(
        "TOKENIZER",
        "unicode",
        "choice",
        "BM25 and highlight words: unicode keeps every script; ascii keeps only a-z and 0-9",
        "models",
        choices=("unicode", "ascii"),
    ),
    _s(
        "HYBRID_FUSION",
        "weighted",
        "choice",
        "how hybrid mode merges BM25 and dense: weighted (min-max score fusion, "
        "measured default) or rrf (reciprocal rank fusion)",
        "models",
        choices=("weighted", "rrf"),
    ),
    _s(
        "HYBRID_DENSE_WEIGHT",
        "0.7",
        "float",
        "dense share of the hybrid fusion (0 is BM25 only, 1 is dense only); "
        "0.6 to 0.8 won on all six benchmark sets",
        "models",
        minimum=0.0,
        maximum=1.0,
    ),
    _s("HNSW_M", "32", "int", "HNSW graph degree", "models", minimum=2),
    _s("HNSW_EF_CONSTRUCTION", "200", "int", "HNSW build effort", "models", minimum=1),
    _s(
        "HNSW_EF",
        "80",
        "int",
        "HNSW search effort; higher is more recall, slower",
        "models",
        minimum=1,
    ),
    _s(
        "REQUIRED_MODES",
        "bm25,dense,hybrid",
        "modes",
        "modes the service must load to start; none starts with whatever loads",
        "models",
    ),
    _s(
        "LLM",
        "",
        "choice",
        "ollama for grounded prose answers; empty is extractive",
        "models",
        choices=("", "none", "ollama"),
    ),
    _s(
        "OLLAMA_HOST",
        "",
        "url",
        f"Ollama server; falls back to OLLAMA_HOST, then {DEFAULT_OLLAMA_HOST}",
        "models",
        example="http://ollama:11434",
    ),
    _s(
        "ANSWER_MATCH",
        "exact",
        "choice",
        "how /answer compares question and evidence words: exact (measured default) "
        "or stem (fewer refusals, lower citation precision on SciFact)",
        "models",
        choices=("exact", "stem"),
    ),
    _s(
        "MIN_FAITHFULNESS",
        "0.6",
        "float",
        "share of a model answer's words its cited passages must back, or the "
        "extractive answer is used",
        "models",
        minimum=0.0,
        maximum=1.0,
    ),
    _s("OLLAMA_MODEL", "llama3.2", "str", "Ollama model for answers and summaries", "models"),
    _s(
        "OLLAMA_TIMEOUT_S",
        "60",
        "float",
        "seconds to wait for one Ollama answer",
        "models",
        minimum=1,
    ),
    # --- documents
    _s(
        "DOCUMENT_API",
        "on",
        "bool",
        "off serves a fixed corpus with no document changes",
        "documents",
    ),
    _s(
        "STORE",
        "",
        "str",
        "where document changes are kept (default <cache>/store); off keeps them in memory",
        "documents",
    ),
    _s(
        "WRITE_TIMEOUT_S",
        "300",
        "float",
        "seconds a document change may take",
        "documents",
        minimum=1,
    ),
    # --- access
    _s(
        "API_KEYS",
        "",
        "str",
        "comma-separated keys; when set, every route but / and the health probes needs one",
        "access",
        secret=True,
        example="change-me",
    ),
    _s("API_KEYS_FILE", "", "file", "file with one key per line", "access"),
    _s(
        "ADMIN_KEYS",
        "",
        "str",
        "keys that may change documents; other keys only read",
        "access",
        secret=True,
    ),
    _s("ADMIN_KEYS_FILE", "", "file", "file with one admin key per line", "access"),
    _s(
        "COLLECTION_KEYS_FILE",
        "",
        "file",
        "lines of '<collection> <key>': only those keys and admin keys may use that collection",
        "access",
    ),
    _s(
        "OPEN_WRITES",
        "",
        "bool",
        "1 allows document changes with no keys (local use only)",
        "access",
    ),
    _s(
        "RATE_LIMIT",
        "",
        "rate",
        "per key (or client address), for example 60/minute",
        "access",
        example="60/minute",
    ),
    _s(
        "CORS_ORIGINS",
        "",
        "str",
        "comma-separated browser origins allowed to call the API",
        "access",
        example="https://shop.example.com",
    ),
    _s(
        "MAX_CONCURRENCY",
        "4",
        "int",
        "search, answer and explain calls run at once",
        "access",
        minimum=1,
    ),
    _s(
        "REQUEST_TIMEOUT_S",
        "30",
        "float",
        "seconds before a call answers 504",
        "access",
        minimum=0.001,
    ),
    _s(
        "QUERY_BATCH",
        "32",
        "int",
        "most queries encoded together when requests arrive at once (1 turns batching off)",
        "running",
        minimum=1,
    ),
    _s(
        "RESULT_CACHE_SIZE",
        "1024",
        "int",
        "searches kept in memory per process (0 turns the cache off)",
        "running",
        minimum=0,
    ),
    _s(
        "RESULT_CACHE_TTL_S",
        "300",
        "float",
        "seconds a cached search stays valid; document changes clear it at once",
        "running",
        minimum=0.001,
    ),
    _s("METRICS_PUBLIC", "", "bool", "1 leaves /metrics open when keys are on", "access"),
    # --- running
    _s(
        "SPLADE",
        "",
        "bool",
        "1 adds the splade mode (needs torch; downloads a 440 MB model; start-up corpus only)",
        "models",
    ),
    _s(
        "COLBERT",
        "",
        "bool",
        "1 adds the colbert late-interaction mode (MaxSim over token embeddings; "
        "needs sentence-transformers; downloads the encoder model)",
        "models",
    ),
    _s("LAZY_START", "", "bool", "1 builds the indexes on the first request", "running"),
    _s(
        "LOG_FORMAT",
        "text",
        "choice",
        "json writes one JSON object per line (the image default)",
        "running",
        choices=("text", "json"),
    ),
    _s(
        "LOG_LEVEL",
        "INFO",
        "choice",
        "DEBUG also logs health probes and scrapes",
        "running",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    ),
    _s(
        "TRACING",
        "",
        "bool",
        "1 turns on W3C trace-context: every request gets a trace id, echoes it in "
        "the response traceparent header and puts it on each log line, so calls "
        "can be followed across services.",
        "running",
    ),
    _s(
        "CONVERSATION_MAX_TURNS",
        "5",
        "int",
        "How many previous turns a conversation session keeps as context for "
        "follow-up questions.",
        "running",
    ),
    _s(
        "CONVERSATION_TTL_S",
        "600",
        "int",
        "Seconds of inactivity after which a conversation session expires.",
        "running",
    ),
)

BY_NAME: dict[str, Setting] = {s.name: s for s in SETTINGS}
GROUPS = {
    "corpus": "What to serve",
    "models": "Models and indexes",
    "documents": "Adding documents while it runs",
    "access": "Access, limits and browsers",
    "running": "Start-up and logs",
}


def parse_rate(value: str, name: str = "NEURALSEARCH_RATE_LIMIT") -> tuple[int, float] | None:
    """``60/minute`` -> ``(60, 60.0)``; empty -> ``None``."""
    value = value.strip().lower()
    if not value:
        return None
    try:
        count_text, period_text = value.split("/", 1)
        count = int(count_text)
        period = _PERIODS[period_text.strip().rstrip("s") or "s"]
    except (ValueError, KeyError) as exc:
        raise SettingsError(f"{name} must look like 60/minute, got {value!r}") from exc
    if count <= 0:
        raise SettingsError(f"{name} needs a positive count, got {value!r}")
    return count, period


def _parse(setting: Setting, raw: str) -> Any:
    name, kind = setting.name, setting.kind
    text = raw.strip()
    if kind in {"str", "file"}:
        if kind == "file" and text and not Path(text).is_file():
            raise SettingsError(f"{name}: no readable file at {text!r}")
        return text
    if kind == "bool":
        if text.lower() in _TRUE:
            return True
        if text.lower() in _FALSE:
            return False
        raise SettingsError(f"{name} must be 1/0, true/false, yes/no or on/off, got {raw!r}")
    if kind in {"int", "float"}:
        try:
            number: float = int(text) if kind == "int" else float(text)
        except ValueError as exc:
            raise SettingsError(
                f"{name} must be a{'n integer' if kind == 'int' else ' number'}, got {raw!r}"
            ) from exc
        if setting.minimum is not None and number < setting.minimum:
            raise SettingsError(f"{name} must be at least {setting.minimum:g}, got {raw!r}")
        if setting.maximum is not None and number > setting.maximum:
            raise SettingsError(f"{name} must be at most {setting.maximum:g}, got {raw!r}")
        return number
    if kind == "choice":
        options = {c.lower(): c for c in setting.choices}
        if text.lower() not in options:
            shown = ", ".join(c or "(empty)" for c in setting.choices)
            raise SettingsError(f"{name} must be one of {shown}; got {raw!r}")
        return options[text.lower()]
    if kind == "rate":
        return parse_rate(text, name)
    if kind == "modes":
        low = text.lower()
        if low in {"none", "-"}:
            return ()
        modes = tuple(dict.fromkeys(m.strip() for m in low.split(",") if m.strip()))
        unknown = [m for m in modes if m not in MODES]
        if unknown:
            raise SettingsError(f"{name} has unknown mode(s) {unknown}; known: {', '.join(MODES)}")
        return modes
    if kind == "url":
        if text and not text.startswith(("http://", "https://")):
            raise SettingsError(f"{name} must start with http:// or https://, got {raw!r}")
        return text.rstrip("/")
    raise AssertionError(f"unknown kind {kind}")  # pragma: no cover


def raw_value(name: str, environ: Mapping[str, str] | None = None) -> str:
    setting = BY_NAME[name]
    env = os.environ if environ is None else environ
    raw = env.get(name)
    # An empty value means "use the default" for settings with one.
    return setting.default if raw is None or (raw.strip() == "" and setting.default) else raw


def value(name: str, environ: Mapping[str, str] | None = None) -> Any:
    """The parsed value of a registered setting (or its default)."""
    if name not in BY_NAME:
        raise KeyError(f"{name} is not a registered setting; add it to neuralsearch.settings")
    return _parse(BY_NAME[name], raw_value(name, environ))


def ollama_host(environ: Mapping[str, str] | None = None) -> str:
    """NEURALSEARCH_OLLAMA_HOST, else Ollama's own OLLAMA_HOST, else localhost."""
    env = os.environ if environ is None else environ
    own = value("NEURALSEARCH_OLLAMA_HOST", env)
    if own:
        return str(own)
    shared = env.get("OLLAMA_HOST", "").strip().rstrip("/")
    if shared:
        return shared if "://" in shared else f"http://{shared}"
    return DEFAULT_OLLAMA_HOST


def validate(environ: Mapping[str, str] | None = None) -> list[str]:
    """Every problem in the environment, one line each (empty when all is well)."""
    env = os.environ if environ is None else environ
    problems: list[str] = []
    for setting in SETTINGS:
        try:
            value(setting.name, env)
        except SettingsError as exc:
            problems.append(str(exc))
    try:
        overlap = value("NEURALSEARCH_CHUNK_OVERLAP", env)
        words = value("NEURALSEARCH_CHUNK_WORDS", env)
        if overlap >= words:
            problems.append(
                "NEURALSEARCH_CHUNK_OVERLAP must be smaller than NEURALSEARCH_CHUNK_WORDS"
            )
    except SettingsError:
        pass
    return problems


def unknown(environ: Mapping[str, str] | None = None) -> list[str]:
    """NEURALSEARCH_* variables that nothing reads: usually a typo. Warned, not fatal."""
    env = os.environ if environ is None else environ
    notes = []
    for name in sorted(env):
        if name.startswith("NEURALSEARCH_") and name not in BY_NAME:
            close = difflib.get_close_matches(name, list(BY_NAME), n=1, cutoff=0.8)
            hint = f" (did you mean {close[0]}?)" if close else ""
            notes.append(f"{name} is not a setting this version reads{hint}")
    return notes


def check(environ: Mapping[str, str] | None = None) -> None:
    """Raise :class:`SettingsError` listing every problem, if there are any."""
    problems = validate(environ)
    if problems:
        raise SettingsError(
            "invalid configuration:\n" + "\n".join(f"  - {line}" for line in problems),
            problems,
        )


def effective(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The value each setting will take, as text, with secrets hidden."""
    out: dict[str, str] = {}
    for setting in SETTINGS:
        raw = raw_value(setting.name, environ)
        out[setting.name] = "***" if setting.secret and raw.strip() else raw
    return out


def render_env_example() -> str:
    """The text of ``.env.example``."""
    lines = [
        "# NeuralSearch settings. Copy to .env and change what you need;",
        "# docker compose reads .env. Every line shows the default.",
        "# Generated by: python -m neuralsearch.settings --env-example > .env.example",
    ]
    for group, title in GROUPS.items():
        lines += ["", f"# --- {title}"]
        for setting in (s for s in SETTINGS if s.group == group):
            extra = (
                f" ({', '.join(c or 'empty' for c in setting.choices)})" if setting.choices else ""
            )
            lines.append(f"# {setting.help}{extra}")
            if setting.default:
                lines.append(f"# {setting.name}={setting.default}")
            else:
                lines.append(f"# {setting.name}={setting.example}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["--env-example"]:
        sys.stdout.write(render_env_example())
        return 0
    if args:
        sys.stderr.write("usage: python -m neuralsearch.settings [--env-example]\n")
        return 2
    width = max(len(s.name) for s in SETTINGS)
    for name, shown in effective().items():
        sys.stdout.write(f"{name:<{width}}  {shown}\n")
    for line in unknown():
        sys.stderr.write(f"warning: {line}\n")
    problems = validate()
    for line in problems:
        sys.stderr.write(f"error: {line}\n")
    return 1 if problems else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
