"""Add, replace and delete documents in a running service, and keep them.

``LiveIndex`` applies changes to every index the service holds:

* BM25 updates postings for changed passages in place (falling back to a
  rebuild only if stored texts drift);
* new passages are encoded once and appended to the dense index (flat, FAISS,
  hnswlib or our own HNSW grow in place);
* the entity graph gains the new passages' entities, loses deleted ones, and
  recomputes document frequencies and edge weights from cached per-passage
  counts so rankings match a cold build;
* deleted or replaced passages are marked dead in the dense index and skipped
  by every search; once they pass a fifth of the index it is rebuilt without
  them (``DenseRetriever.compact``).

``DocumentStore`` makes the changes durable: an append-only ``log.jsonl`` of
operations plus one ``.npy`` file of vectors per added batch. On start the
service replays the log on top of the base corpus, reusing the saved vectors
when they were made by the same encoder, so a restart does not re-encode.

Readers (searches) and writers (changes) share a readers-writer lock: many
searches run at once, a change waits for them to finish and holds new ones
back only while it swaps the indexes. Encoding happens before the lock.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("neuralsearch.api")

MAX_TEXT_CHARS = 1_000_000
CHUNK_SEPARATOR = "#"


class DocumentError(ValueError):
    """A request to change documents that cannot be applied."""


class RWLock:
    """Many readers or one writer; a waiting writer blocks new readers."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers = 0
        self._writer = False
        self._waiting_writers = 0

    @contextmanager
    def read(self) -> Iterator[None]:
        with self._cond:
            while self._writer or self._waiting_writers:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def write(self) -> Iterator[None]:
        with self._cond:
            self._waiting_writers += 1
            while self._writer or self._readers:
                self._cond.wait()
            self._waiting_writers -= 1
            self._writer = True
        try:
            yield
        finally:
            with self._cond:
                self._writer = False
                self._cond.notify_all()


@dataclass(frozen=True)
class NewDocument:
    """One document as a client sends it."""

    id: str
    text: str
    title: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def full_text(self) -> str:
        return f"{self.title}. {self.text}" if self.title else self.text


def passages_of(doc_id: str, ids: Sequence[str]) -> list[str]:
    """Passage ids that belong to ``doc_id`` (itself, or its ``#n`` chunks)."""
    prefix = doc_id + CHUNK_SEPARATOR
    return [pid for pid in ids if pid == doc_id or pid.startswith(prefix)]


class DocumentStore:
    """Append-only log of changes plus saved vectors, in one folder."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.log_path = self.root / "log.jsonl"
        self.vector_dir = self.root / "vectors"

    def ensure(self) -> None:
        self.vector_dir.mkdir(parents=True, exist_ok=True)

    def operations(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        ops: list[dict[str, Any]] = []
        with self.log_path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    op = json.loads(line)
                except json.JSONDecodeError:
                    # A crash mid-append leaves at most a partial last line.
                    logger.warning("%s:%d: skipping a damaged log line", self.log_path, number)
                    continue
                if isinstance(op, dict) and op.get("op") in {"add", "delete"}:
                    ops.append(op)
        return ops

    def append(self, op: Mapping[str, Any]) -> None:
        self.ensure()
        line = json.dumps(op, ensure_ascii=False, separators=(",", ":"))
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def save_vectors(self, name: str, vectors: np.ndarray) -> None:
        self.ensure()
        target = self.vector_dir / name
        tmp = target.with_name(target.name + ".tmp.npy")
        np.save(tmp, np.asarray(vectors, dtype=np.float32), allow_pickle=False)
        os.replace(tmp, target)

    def load_vectors(self, name: str, rows: int, dim: int) -> np.ndarray | None:
        path = self.vector_dir / Path(name).name
        try:
            vectors = np.load(path, allow_pickle=False)
        except (OSError, ValueError):
            return None
        if vectors.ndim != 2 or vectors.shape != (rows, dim):
            return None
        return np.asarray(vectors, dtype=np.float32)


Encoder = Callable[[Sequence[str]], np.ndarray]
Chunker = Callable[[str], list[str]]


class LiveIndex:
    """Applies document changes to the service's indexes and records them."""

    def __init__(
        self,
        texts: dict[str, str],
        corpus_ids: list[str],
        bm25: Any | None = None,
        dense: Any | None = None,
        graph: Any | None = None,
        encode: Encoder | None = None,
        encoder_name: str = "",
        chunk: Chunker | None = None,
        chunk_signature: str = "",
        store: DocumentStore | None = None,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.texts = texts
        self.corpus_ids = corpus_ids
        self.bm25 = bm25
        self.dense = dense
        self.graph = graph
        self.encode = encode
        self.encoder_name = encoder_name
        self.chunk = chunk or (lambda text: [text])
        self.chunk_signature = chunk_signature
        self.store = store
        self.on_change = on_change
        self.lock = RWLock()
        self._write_mutex = threading.Lock()
        self._metadata: dict[str, dict[str, Any]] = {}
        self._titles: dict[str, str] = {}
        self._batch = 0
        self.last_change: float | None = None

    # ----------------------------------------------------------------- reads
    def is_visible(self, doc_id: str) -> bool:
        return doc_id in self.texts

    def document(self, doc_id: str) -> dict[str, Any] | None:
        with self.lock.read():
            passages = passages_of(doc_id, self.corpus_ids)
            passages = [pid for pid in passages if pid in self.texts]
            if not passages:
                return None
            return {
                "id": doc_id,
                "passages": [{"id": pid, "text": self.texts[pid]} for pid in passages],
                "title": self._titles.get(doc_id, ""),
                "metadata": self._metadata.get(doc_id, {}),
            }

    def info(self, doc_id: str) -> tuple[str | None, dict[str, Any]]:
        """Title (``None`` when the document was not added here) and metadata."""
        return self._titles.get(doc_id), self._metadata.get(doc_id, {})

    def stats(self) -> dict[str, Any]:
        return {
            "passages": len(self.texts),
            "removed_vectors": len(self.dense.dead) if self.dense is not None else 0,
            "store": str(self.store.root) if self.store else None,
            "last_change": self.last_change,
        }

    # ---------------------------------------------------------------- writes
    def add(self, documents: Sequence[NewDocument]) -> dict[str, Any]:
        """Add or replace documents; returns counts."""
        self._check(documents)
        with self._write_mutex:
            self._batch += 1
            batch = f"{int(time.time() * 1000)}-{self._batch}.npy"
            result = self._add(documents, batch=batch, vectors=None)
            if self.store is not None:
                if result["vectors"] is not None:
                    self.store.save_vectors(batch, result["vectors"])
                self.store.append(
                    {
                        "op": "add",
                        "at": time.time(),
                        "encoder": self.encoder_name,
                        "chunking": self.chunk_signature,
                        "vectors": batch if result["vectors"] is not None else None,
                        "documents": [
                            {
                                "id": d.id,
                                "title": d.title,
                                "text": d.text,
                                "metadata": dict(d.metadata),
                            }
                            for d in documents
                        ],
                        "passages": result["passage_ids"],
                    }
                )
        return {
            "added": result["added"],
            "replaced": result["replaced"],
            "passages": len(result["passage_ids"]),
            "documents": len(self.texts),
        }

    def delete(self, doc_id: str) -> int:
        """Delete a document (all its passages); returns passages removed."""
        with self._write_mutex:
            removed = self._delete([doc_id])
            if removed and self.store is not None:
                self.store.append({"op": "delete", "at": time.time(), "id": doc_id})
        return removed

    def replay(self) -> dict[str, int]:
        """Apply the store's log on top of the base corpus (at start-up)."""
        if self.store is None:
            return {"operations": 0}
        applied = 0
        reused = 0
        for op in self.store.operations():
            try:
                if op["op"] == "delete":
                    self._delete([str(op["id"])])
                else:
                    docs = [
                        NewDocument(
                            id=str(d["id"]),
                            text=str(d["text"]),
                            title=str(d.get("title") or ""),
                            metadata=dict(d.get("metadata") or {}),
                        )
                        for d in op["documents"]
                    ]
                    vectors = None
                    passages = op.get("passages") or []
                    if (
                        op.get("vectors")
                        and self.dense is not None
                        and op.get("encoder") == self.encoder_name
                        and op.get("chunking", "") == self.chunk_signature
                        and list(self._split(docs)) == passages
                    ):
                        vectors = self.store.load_vectors(
                            str(op["vectors"]), len(passages), self.dense.index.dim
                        )
                        reused += vectors is not None
                    self._add(docs, batch=str(op.get("vectors") or ""), vectors=vectors)
                applied += 1
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("skipping a stored change that cannot be applied: %s", exc)
        return {"operations": applied, "vector_batches_reused": reused}

    # -------------------------------------------------------------- internals
    def _check(self, documents: Sequence[NewDocument]) -> None:
        if not documents:
            raise DocumentError("no documents given")
        seen: set[str] = set()
        for doc in documents:
            if not doc.id or doc.id != doc.id.strip():
                raise DocumentError(f"document id {doc.id!r} is empty or has spaces at the ends")
            if CHUNK_SEPARATOR in doc.id:
                raise DocumentError(f"document id {doc.id!r} must not contain '#'")
            if doc.id in seen:
                raise DocumentError(f"document id {doc.id!r} appears twice in the request")
            seen.add(doc.id)
            if not doc.text.strip():
                raise DocumentError(f"document {doc.id!r} has no text")
            if len(doc.text) > MAX_TEXT_CHARS:
                raise DocumentError(f"document {doc.id!r} is over {MAX_TEXT_CHARS} characters")

    def _split(self, documents: Sequence[NewDocument]) -> dict[str, str]:
        passages: dict[str, str] = {}
        for doc in documents:
            chunks = [c for c in self.chunk(doc.full_text()) if c.strip()]
            if len(chunks) == 1:
                passages[doc.id] = chunks[0]
            else:
                for n, chunk in enumerate(chunks):
                    passages[f"{doc.id}{CHUNK_SEPARATOR}{n}"] = chunk
        return passages

    def _add(
        self, documents: Sequence[NewDocument], batch: str, vectors: np.ndarray | None
    ) -> dict[str, Any]:
        passages = self._split(documents)
        ids = list(passages)
        if self.dense is not None and vectors is None:
            if self.encode is None:
                raise DocumentError("no encoder loaded; cannot add documents to dense search")
            vectors = np.asarray(self.encode([passages[pid] for pid in ids]), dtype=np.float32)
        with self.lock.write():
            removed: dict[str, str] = {}
            replaced = 0
            for doc in documents:
                gone = self._remove_passages(doc.id, refresh_graph=False)
                replaced += bool(gone)
                removed.update(gone)
            for doc in documents:
                if doc.metadata:
                    self._metadata[doc.id] = dict(doc.metadata)
                self._titles[doc.id] = doc.title
            if self.dense is not None and vectors is not None:
                self.dense.add(ids, vectors)
            known = set(self.corpus_ids)
            self.corpus_ids.extend(pid for pid in ids if pid not in known)
            self.texts.update(passages)
            self._refresh_lexical(removed, passages)
            if self.graph is not None:
                from neuralsearch.graph.build import update_passages

                update_passages(self.graph, remove=list(removed), add=passages)
            self._maybe_compact()
            self._touched()
        return {
            "added": len(documents) - replaced,
            "replaced": replaced,
            "passage_ids": ids,
            "vectors": vectors,
        }

    def _remove_passages(self, doc_id: str, *, refresh_graph: bool = True) -> dict[str, str]:
        """Remove a document's passages from texts, the id list, dense and graph.

        Returns the removed passages with their texts, which BM25 needs to take
        them out of its postings.
        """
        passages = [pid for pid in passages_of(doc_id, self.corpus_ids) if pid in self.texts]
        if not passages:
            return {}
        removed = {pid: self.texts.pop(pid) for pid in passages}
        gone = set(passages)
        self.corpus_ids[:] = [pid for pid in self.corpus_ids if pid not in gone]
        if self.dense is not None:
            self.dense.remove(passages)
        if refresh_graph and self.graph is not None:
            from neuralsearch.graph.build import remove_passages

            remove_passages(self.graph, passages)
        self._metadata.pop(doc_id, None)
        self._titles.pop(doc_id, None)
        return removed

    def _delete(self, doc_ids: Sequence[str]) -> int:
        with self.lock.write():
            removed: dict[str, str] = {}
            for doc_id in doc_ids:
                removed.update(self._remove_passages(doc_id, refresh_graph=False))
            if removed:
                self._refresh_lexical(removed, {})
                if self.graph is not None:
                    from neuralsearch.graph.build import remove_passages

                    remove_passages(self.graph, list(removed))
                self._maybe_compact()
                self._touched()
        return len(removed)

    def _maybe_compact(self) -> None:
        dense = self.dense
        if dense is not None and len(dense.dead) > max(256, len(dense.corpus_ids) // 5):
            started = time.perf_counter()
            dropped = dense.compact()
            logger.info(
                "dense index compacted: %d removed vectors dropped in %.1f s",
                dropped,
                time.perf_counter() - started,
            )

    def _refresh_lexical(self, removed: Mapping[str, str], added: Mapping[str, str]) -> None:
        """Bring BM25 in line with a change: in place when it can, else rebuilt."""
        if self.bm25 is None:
            return

        def everything() -> tuple[list[str], list[str]]:
            ids = [pid for pid in self.corpus_ids if pid in self.texts]
            return ids, [self.texts[pid] for pid in ids]

        update = getattr(self.bm25, "update", None)
        if update is None:
            self.bm25.rebuild(*everything())
            return
        how = update(removed, added, everything)
        if how != "incremental":
            logger.warning("BM25 was rebuilt in full: a removed passage no longer matched")

    def _touched(self) -> None:
        self.last_change = time.time()
        if self.on_change is not None:
            self.on_change()


class VisibleRetriever:
    """Wraps a retriever so searches never overlap a change, nor return a deleted id.

    Every other attribute (``explain``, ``graph_obj``, ``stats``) passes through.
    """

    def __init__(self, inner: Any, live: LiveIndex) -> None:
        self._inner = inner
        self._live = live
        self.name = getattr(inner, "name", "retriever")

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        with self._live.lock.read():
            hits = self._inner.search(query, k=k)
            return [(d, s) for d, s in hits if self._live.is_visible(d)]

    def stats(self) -> dict[str, Any]:
        stats = dict(self._inner.stats())
        stats["live"] = self._live.stats()
        return stats

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)
