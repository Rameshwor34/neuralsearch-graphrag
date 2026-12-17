"""Which exact model files the service runs: pinned Hugging Face revisions.

A model name such as ``BAAI/bge-small-en-v1.5`` follows its repository's
``main`` branch, so a push upstream can change every embedding the next time a
container downloads it, and vectors cached before and after no longer match.
Each model we ship is pinned to a commit here; the embedding cache records the
revision it was built with and is rebuilt when it changes.

``NEURALSEARCH_MODEL_REVISION`` overrides the dense model's pin (a commit,
tag or branch); ``main`` follows the branch on purpose.
"""

from __future__ import annotations

import os
from pathlib import Path

#: Hugging Face commit per model. An empty string means "not pinned yet": the
#: model follows ``main`` and the cache records the commit it resolved to.
PINNED_REVISIONS: dict[str, str] = {
    "BAAI/bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "BAAI/bge-base-en-v1.5": "",
    "BAAI/bge-large-en-v1.5": "",
    "intfloat/e5-small-v2": "",
    "intfloat/e5-base-v2": "",
    "intfloat/e5-large-v2": "",
    "intfloat/multilingual-e5-small": "",
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "naver/splade-cocondenser-ensembledistil": "",
}


def pinned_revision(hf_name: str) -> str | None:
    """The commit to load for ``hf_name``, or ``None`` to follow ``main``."""
    return PINNED_REVISIONS.get(hf_name) or None


def _hub_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    return Path(home) / "hub"


def resolved_revision(hf_name: str, revision: str | None = None) -> str:
    """The commit a model name and revision point to in the local cache.

    A full 40-character commit is returned as given. A branch or tag is looked
    up in the Hugging Face cache (``refs/<name>``); ``unresolved:<name>`` when
    the model has not been downloaded yet.
    """
    ref = revision or "main"
    if len(ref) == 40 and all(c in "0123456789abcdef" for c in ref):
        return ref
    folder = _hub_dir() / ("models--" + hf_name.replace("/", "--")) / "refs" / ref
    try:
        return folder.read_text(encoding="utf-8").strip() or f"unresolved:{ref}"
    except OSError:
        return f"unresolved:{ref}"
