"""Named collections: several corpora served by one process.

The corpus picked by ``NEURALSEARCH_CORPUS`` (or ``NEURALSEARCH_DATASET``) is
the ``default`` collection. ``NEURALSEARCH_COLLECTIONS`` names a folder whose
entries become more collections: each subfolder, and each ``.jsonl``, ``.csv``,
``.txt``, ``.md`` or ``.pdf`` file, is one collection named after it::

    /app/collections/
        acme/            -> collection "acme" (every file inside)
        globex.jsonl     -> collection "globex"

Each collection has its own indexes, document store and caches; the models are
loaded once and shared. Collections build one after another in the background,
the default first, so memory does not peak with every build at once.

``NEURALSEARCH_COLLECTION_KEYS_FILE`` keeps tenants apart: a line
``acme sk-acme-1`` means only that key (and admin keys) may use ``acme``.
Collections the file does not mention are open to every valid key.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException

if TYPE_CHECKING:
    from neuralsearch.api.main import ServiceHolder
    from neuralsearch.api.service import SearchService

logger = logging.getLogger("neuralsearch.collections")

DEFAULT = "default"
NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
_NAME_RE = re.compile(NAME_PATTERN)
_SUFFIXES = (".jsonl", ".csv", ".txt", ".md", ".pdf")


class CollectionError(ValueError):
    """The collections folder or the collection keys file is not usable."""


def collection_name(path: Path) -> str:
    """Name for a folder or file: lower case, other characters become '-'."""
    stem = path.name if path.is_dir() else path.stem
    name = re.sub(r"[^a-z0-9_-]+", "-", stem.lower()).strip("-_")
    return name[:64]


def discover(folder: str | Path) -> dict[str, Path]:
    """Map collection name to source for each entry of ``folder``."""
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise CollectionError(f"NEURALSEARCH_COLLECTIONS={str(folder)!r} is not a folder")
    found: dict[str, Path] = {}
    for entry in sorted(root.iterdir()):
        if entry.name.startswith("."):
            continue
        if not entry.is_dir() and entry.suffix.lower() not in _SUFFIXES:
            continue
        name = collection_name(entry)
        if not _NAME_RE.match(name):
            raise CollectionError(f"{entry.name!r} does not give a usable collection name")
        if name == DEFAULT:
            raise CollectionError(f"{entry.name!r}: 'default' is the main corpus's name")
        if name in found:
            raise CollectionError(
                f"{found[name].name!r} and {entry.name!r} both make collection {name!r}"
            )
        found[name] = entry
    return found


def read_collection_keys(file: str | Path) -> dict[str, frozenset[str]]:
    """Parse ``<collection> <key>`` lines; ``#`` starts a comment."""
    keys: dict[str, set[str]] = {}
    for number, raw in enumerate(Path(file).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2 or not _NAME_RE.match(parts[0]):
            raise CollectionError(
                f"collection keys file line {number}: expected '<collection> <key>'"
            )
        keys.setdefault(parts[0], set()).add(parts[1])
    return {name: frozenset(found) for name, found in keys.items()}


class CollectionRegistry:
    """The service holder of each collection, with per-collection access rules."""

    def __init__(
        self,
        holders: Mapping[str, ServiceHolder],
        keys: Mapping[str, frozenset[str]] | None = None,
    ) -> None:
        if DEFAULT not in holders:
            raise ValueError("the registry needs a 'default' collection")
        self.holders = dict(holders)
        self.keys = dict(keys or {})
        unknown = sorted(set(self.keys) - set(self.holders))
        if unknown:
            raise CollectionError(
                "collection keys name collections that do not exist: " + ", ".join(unknown)
            )
        self._started = False
        self._lock = threading.Lock()

    @property
    def names(self) -> list[str]:
        return [DEFAULT, *sorted(n for n in self.holders if n != DEFAULT)]

    @property
    def default(self) -> ServiceHolder:
        return self.holders[DEFAULT]

    # ------------------------------------------------------------- access
    def allowed(self, name: str, matches: Callable[[frozenset[str]], bool]) -> bool:
        """Whether the caller may use ``name``; ``matches`` tests the caller's key."""
        restricted = self.keys.get(name)
        return restricted is None or matches(restricted)

    def holder(self, name: str, matches: Callable[[frozenset[str]], bool]) -> ServiceHolder:
        """The holder for ``name``; 404 when unknown or not open to this caller.

        Both cases answer 404, so a key cannot learn which collections exist.
        """
        found = self.holders.get(name)
        if found is None or not self.allowed(name, matches):
            raise HTTPException(status_code=404, detail=f"no collection {name!r}")
        return found

    def get(self, name: str, matches: Callable[[frozenset[str]], bool]) -> SearchService:
        return self.holder(name, matches).get()

    # ------------------------------------------------------------- building
    def start(self) -> None:
        """Build every collection in one background thread, the default first."""
        with self._lock:
            if self._started:
                return
            self._started = True
        queue = [self.holders[name] for name in self.names if self.holders[name].queue()]
        if not queue:
            return

        def build_all() -> None:
            for holder in queue:
                holder.build()

        threading.Thread(target=build_all, name="neuralsearch-build", daemon=True).start()

    @property
    def ready(self) -> bool:
        return all(h.status == "ready" for h in self.holders.values())

    def describe(self, names: Iterable[str] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in names if names is not None else self.names:
            holder = self.holders[name]
            info = holder.describe()
            if holder.service is not None:
                info["corpus"] = holder.service.corpus_name
                info["passages"] = len(holder.service.corpus_ids)
                info["modes"] = holder.service.modes
            out[name] = info
        return out


def collection_builder(name: str, source: Path) -> Callable[[], SearchService]:
    """Build one collection from its folder or file with the shared settings."""

    def build() -> SearchService:
        from neuralsearch import settings as cfg
        from neuralsearch.api.bootstrap import build_service
        from neuralsearch.data.corpus import load_documents

        corpus = load_documents(
            source,
            name=name,
            max_words=cfg.value("NEURALSEARCH_CHUNK_WORDS"),
            overlap=cfg.value("NEURALSEARCH_CHUNK_OVERLAP"),
        )
        logger.info("building collection %s from %s", name, source)
        return build_service(dataset=corpus)

    return build
