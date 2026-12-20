"""ColBERT-style late-interaction retrieval.

ColBERT encodes queries and passages into token-level embeddings instead of a
single pooled vector, and scores a query against a passage with MaxSim: for each
query token take its best-matching passage token (cosine similarity), then sum
over query tokens. This is more expressive than single-vector dense search at
the cost of storing and scanning token embeddings.

The retriever implements the same :class:`neuralsearch.retrieval.Retriever`
protocol as BM25 and dense, so it plugs straight into
:class:`neuralsearch.hybrid.retriever.HybridRetriever` as a third fusion member
-- the roadmap's "late interaction" idea.

Token embeddings are cached on disk per corpus (model, revision and passage
hash), so a container restart reuses them instead of re-encoding.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from neuralsearch.cache import TTLCache
from neuralsearch.config import CACHE_DIR
from neuralsearch.dense.encoder import resolve_spec
from neuralsearch.models import pinned_revision, resolved_revision

logger = logging.getLogger(__name__)

#: Bumped when the on-disk cache layout changes.
CACHE_FORMAT = 1
#: Default ColBERT model: same encoder family as dense, no extra download.
DEFAULT_MODEL = "bge-small-en-v1.5"


def _l2_normalise_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class ColBERTIndex:
    """Flat index of per-passage token embeddings with exact MaxSim search."""

    def __init__(self) -> None:
        self.embeddings: np.ndarray | None = None  # (total_tokens, dim), normalised
        self.offsets: np.ndarray | None = None  # (n_passages + 1,) int64
        self.corpus_ids: list[str] = []
        self.build_time_s: float = 0.0
        self.dead: set[int] = set()
        self._positions: dict[str, list[int]] | None = None

    def _position_map(self) -> dict[str, list[int]]:
        if self._positions is None:
            positions: dict[str, list[int]] = {}
            for i, doc_id in enumerate(self.corpus_ids):
                positions.setdefault(doc_id, []).append(i)
            self._positions = positions
        return self._positions

    # ------------------------------------------------------------------ build
    def build(self, passage_embeddings: Sequence[np.ndarray], corpus_ids: Sequence[str]) -> None:
        """Build from one ``(tokens, dim)`` array per passage."""
        start = time.perf_counter()
        self.corpus_ids = list(corpus_ids)
        self.dead = set()
        self._positions = None
        parts = [np.asarray(e, dtype=np.float32) for e in passage_embeddings]
        self.offsets = np.zeros(len(parts) + 1, dtype=np.int64)
        total = 0
        for i, part in enumerate(parts):
            self.offsets[i] = total
            total += int(part.shape[0])
        self.offsets[len(parts)] = total
        dim = parts[0].shape[1] if parts else 0
        if parts:
            self.embeddings = _l2_normalise_rows(np.vstack(parts))
        else:
            self.embeddings = np.zeros((0, dim), dtype=np.float32)
        self.build_time_s = time.perf_counter() - start

    # ---------------------------------------------------------------- changes
    def add(self, passage_embeddings: Sequence[np.ndarray], doc_ids: Sequence[str]) -> None:
        """Append passages; replace any id already indexed (marks its tokens dead)."""
        self.remove(list(doc_ids))
        parts = [np.asarray(e, dtype=np.float32) for e in passage_embeddings]
        if not parts:
            return
        positions = self._position_map()
        start = len(self.corpus_ids)
        self.corpus_ids.extend(doc_ids)
        old_embeddings = (
            self.embeddings
            if self.embeddings is not None
            else np.zeros((0, parts[0].shape[1]), dtype=np.float32)
        )
        old_offsets = self.offsets if self.offsets is not None else np.zeros(1, dtype=np.int64)
        new_embeddings = _l2_normalise_rows(np.vstack(parts))
        new_offsets = np.zeros(len(self.corpus_ids) + 1, dtype=np.int64)
        running = 0
        for i in range(start):
            new_offsets[i] = running
            running += int(old_offsets[i + 1] - old_offsets[i])
        for j, part in enumerate(parts):
            new_offsets[start + j] = running
            running += int(part.shape[0])
        new_offsets[len(self.corpus_ids)] = running
        self.offsets = new_offsets
        self.embeddings = np.vstack([old_embeddings, new_embeddings])
        for offset, doc_id in enumerate(doc_ids):
            positions.setdefault(doc_id, []).append(start + offset)

    def remove(self, doc_ids: Sequence[str]) -> int:
        """Mark passages as removed; returns how many passages were dropped."""
        positions = self._position_map()
        removed = 0
        for doc_id in doc_ids:
            for position in positions.pop(doc_id, []):
                self.dead.add(position)
                removed += 1
        return removed

    def compact(self) -> int:
        """Rebuild without removed passages; returns passages dropped."""
        if not self.dead:
            return 0
        offsets = self.offsets
        embeddings = self.embeddings
        if offsets is None or embeddings is None:
            return 0
        keep = [i for i in range(len(self.corpus_ids)) if i not in self.dead]
        dropped = len(self.dead)
        # Rebuild embeddings/offsets over kept passages.
        parts = []
        new_offsets = np.zeros(len(keep) + 1, dtype=np.int64)
        running = 0
        for new_i, old_i in enumerate(keep):
            s, e = int(offsets[old_i]), int(offsets[old_i + 1])
            parts.append(embeddings[s:e])
            running += e - s
            new_offsets[new_i + 1] = running
        self.offsets = new_offsets
        if parts:
            self.embeddings = _l2_normalise_rows(np.vstack(parts))
        else:
            self.embeddings = np.zeros((0, self.dim), dtype=np.float32)
        self.corpus_ids = [self.corpus_ids[i] for i in keep]
        self.dead = set()
        self._positions = None
        return dropped

    # ------------------------------------------------------------------- search
    @property
    def dim(self) -> int:
        if self.embeddings is not None:
            return int(self.embeddings.shape[1])
        return 0

    def search_vector(self, query_embeddings: np.ndarray, k: int = 100) -> list[tuple[int, float]]:
        """MaxSim of normalised ``(q_len, dim)`` query tokens vs every passage.

        Returns ``(position, score)`` pairs, best first. Dead positions are
        skipped.
        """
        if self.embeddings is None or self.embeddings.shape[0] == 0:
            return []
        n_passages = len(self.corpus_ids)
        if n_passages == 0:
            return []
        embeddings = self.embeddings
        offsets = self.offsets
        if embeddings is None or offsets is None:
            return []
        sim = query_embeddings @ embeddings.T  # (q_len, total_tokens)
        starts = offsets[:-1]  # (n_passages,)
        scores = np.zeros(n_passages, dtype=np.float32)
        for q in range(int(query_embeddings.shape[0])):
            scores += np.maximum.reduceat(sim[q], starts)
        dead = self.dead
        if dead:
            live_mask = np.array([i not in dead for i in range(n_passages)], dtype=bool)
            live_idx = np.nonzero(live_mask)[0]
            live_scores = scores[live_mask]
        else:
            live_idx = np.arange(n_passages)
            live_scores = scores
        k_eff = min(k, len(live_idx))
        if k_eff >= len(live_idx):
            order = live_idx[np.argsort(-live_scores, kind="stable")]
        else:
            top = np.argpartition(-live_scores, k_eff - 1)[:k_eff]
            order = live_idx[top[np.argsort(-live_scores[top], kind="stable")]]
        return [(int(i), float(scores[i])) for i in order]

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "colbert",
            "passages": len(self.corpus_ids),
            "tokens": int(self.embeddings.shape[0]) if self.embeddings is not None else 0,
            "dim": self.dim,
            "build_time_s": round(self.build_time_s, 3),
            "removed_passages": len(self.dead),
        }


class ColBERTEncoder:
    """Sentence-transformer that yields token embeddings (per-token vectors)."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        device: str = "auto",
        batch_size: int = 32,
        max_length: int | None = None,
        cache_dir: Path | None = None,
        show_progress: bool = True,
        revision: str | None = None,
    ) -> None:
        self.model_name = model
        self.hf_name = resolve_spec(model).hf_name
        self.revision = revision or pinned_revision(self.hf_name)
        self._device_arg = device
        self._batch_size = batch_size
        self._max_length = max_length or 512
        self._cache_dir = Path(cache_dir or CACHE_DIR / "embeddings")
        self._show_progress = show_progress
        self._model: Any = None
        self._device: str | None = None

    @property
    def device(self) -> str:
        if self._device is None:
            if self._device_arg != "auto":
                self._device = self._device_arg
            else:
                try:
                    import torch

                    self._device = "cuda" if torch.cuda.is_available() else "cpu"
                except ImportError:
                    self._device = "cpu"
        return self._device

    @property
    def name(self) -> str:
        return self.model_name.split("/")[-1]

    @property
    def dim(self) -> int:
        model = self.model
        get_dim = getattr(model, "get_embedding_dimension", None)
        if get_dim is None:
            get_dim = model.get_sentence_embedding_dimension
        return int(get_dim())

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.hf_name, device=self.device, revision=self.revision
            )
            self._model.max_seq_length = self._max_length
            self._model.eval()
        return self._model

    # --------------------------------------------------------------- encoding
    def _encode_tokens(self, texts: Sequence[str], prefix: str) -> list[np.ndarray]:
        if not texts:
            return []
        prepared = [prefix + text if prefix else text for text in texts]
        raw = self.model.encode(
            prepared,
            batch_size=self._batch_size,
            convert_to_numpy=True,
            output_value="token_embeddings",
            show_progress_bar=self._show_progress and len(prepared) > 1000,
        )
        out: list[np.ndarray] = []
        for item in raw:
            matrix = np.asarray(item, dtype=np.float32)
            out.append(_l2_normalise_rows(matrix))
        return out

    def encode_query_tokens(self, text: str) -> np.ndarray:
        """Normalised token embeddings for one query, ``(q_len, dim)``."""
        return self._encode_tokens([text], "")[0]

    def encode_passage_tokens(self, passages: Sequence[str]) -> list[np.ndarray]:
        """Normalised token embeddings per passage."""
        return self._encode_tokens(passages, "")

    # --------------------------------------------------------------- cache
    def cache_path(self, dataset: str) -> Path:
        safe = dataset.replace("/", "_")
        return self._cache_dir / self.name / f"{safe}.colbert"

    def cache_fingerprint(self, passages: Sequence[str]) -> dict[str, Any]:
        digest = hashlib.sha256()
        for text in passages:
            digest.update(text.encode("utf-8"))
            digest.update(b"\x00")
        revision = resolved_revision(self.hf_name, self.revision)
        if revision.startswith("unresolved:"):
            _ = self.model
            revision = resolved_revision(self.hf_name, self.revision)
        return {
            "format": CACHE_FORMAT,
            "model": self.hf_name,
            "revision": revision,
            "count": len(passages),
            "dim": self.dim,
            "corpus_sha256": digest.hexdigest(),
        }

    def encode_corpus_cached(
        self,
        dataset: str,
        passages: Sequence[str],
        expected_count: int | None = None,
        force: bool = False,
    ) -> list[np.ndarray]:
        """Encode passage token embeddings once and reuse the cached files."""
        materialised = list(passages)
        if expected_count is not None and len(materialised) != expected_count:
            raise ValueError(f"expected {expected_count} passages, got {len(materialised)}")
        base = self.cache_path(dataset)
        emb_path = base.with_suffix(".embeddings.npy")
        off_path = base.with_suffix(".offsets.npy")
        meta_path = base.with_suffix(".json")
        wanted = self.cache_fingerprint(materialised)
        if not force and emb_path.exists() and off_path.exists():
            reason = self._cache_mismatch(meta_path, wanted, emb_path, off_path, len(materialised))
            if reason is None:
                embeddings = np.load(emb_path, mmap_mode="r", allow_pickle=False)
                offsets = np.load(off_path, mmap_mode="r", allow_pickle=False)
                return [embeddings[s:e] for s, e in itertools.pairwise(offsets)]
            logger.info("re-encoding colbert corpus %s: %s", dataset, reason)
        tokens = self.encode_passage_tokens(materialised)
        if not tokens:
            arrays = [np.zeros((0, self.dim), dtype=np.float32)]
        else:
            arrays = tokens
        embeddings = np.vstack([_l2_normalise_rows(a) if a.shape[0] else a for a in arrays])
        offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
        running = 0
        for i, a in enumerate(arrays):
            offsets[i] = running
            running += int(a.shape[0])
        offsets[len(arrays)] = running
        base.parent.mkdir(parents=True, exist_ok=True)
        meta_path.unlink(missing_ok=True)
        emb_path.unlink(missing_ok=True)
        off_path.unlink(missing_ok=True)
        emb_tmp = base.with_name(base.name + ".embeddings.npy.tmp.npy")
        off_tmp = base.with_name(base.name + ".offsets.npy.tmp.npy")
        np.save(emb_tmp, embeddings)
        np.save(off_tmp, offsets)
        os.replace(emb_tmp, emb_path)
        os.replace(off_tmp, off_path)
        meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
        meta_tmp.write_text(json.dumps(wanted, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(meta_tmp, meta_path)
        return tokens

    @staticmethod
    def _cache_mismatch(
        meta_path: Path, wanted: dict[str, Any], emb_path: Path, off_path: Path, count: int
    ) -> str | None:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return "no metadata next to the cached token embeddings"
        except (OSError, json.JSONDecodeError) as exc:
            return f"unreadable cache metadata ({exc})"
        changed = sorted(k for k in wanted if meta.get(k) != wanted[k])
        if changed:
            return "changed since the cache was built: " + ", ".join(changed)
        try:
            embeddings = np.load(emb_path, mmap_mode="r", allow_pickle=False)
            offsets = np.load(off_path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as exc:
            return f"unreadable cached vectors ({exc})"
        if embeddings.shape[1] != wanted["dim"]:
            return f"embedding dim {embeddings.shape[1]} != wanted {wanted['dim']}"
        if int(offsets[-1]) != embeddings.shape[0]:
            return "offsets and embeddings disagree on token count"
        if len(offsets) - 1 != count:
            return f"offsets cover {len(offsets) - 1} passages, wanted {count}"
        return None


class ColBERTRetriever:
    """Late-interaction retriever: MaxSim over token embeddings.

    Implements the shared :class:`neuralsearch.retrieval.Retriever` protocol so it
    can be fused with BM25 and dense in :class:`HybridRetriever`.
    """

    name = "colbert"

    def __init__(
        self,
        encoder: ColBERTEncoder,
        corpus_ids: Sequence[str],
        passage_embeddings: Sequence[np.ndarray],
        label: str | None = None,
    ) -> None:
        self.encoder = encoder
        self.index = ColBERTIndex()
        self.index.build(passage_embeddings, corpus_ids)
        # Recent query token embeddings (a query always encodes the same way).
        self._cache: TTLCache[np.ndarray] = TTLCache(maxsize=4096)
        if label:
            self.name = label

    @property
    def corpus_ids(self) -> list[str]:
        """The index's live id list, updated by add, replace and compact."""
        return self.index.corpus_ids

    # ---------------------------------------------------------------- changes
    def add(self, doc_ids: Sequence[str], passage_embeddings: Sequence[np.ndarray]) -> None:
        ids = list(doc_ids)
        if len(ids) != len(passage_embeddings):
            raise ValueError(f"{len(ids)} ids for {len(passage_embeddings)} embedding sets")
        if not ids:
            return
        self.index.add(passage_embeddings, ids)

    def remove(self, doc_ids: Sequence[str]) -> int:
        return self.index.remove(list(doc_ids))

    def compact(self) -> int:
        return self.index.compact()

    # ------------------------------------------------------------------- search
    def _encode_query(self, query: str) -> np.ndarray:
        cached = self._cache.get(query)
        if cached is None:
            cached = self.encoder.encode_query_tokens(query)
            self._cache.put(query, cached)
        return cached

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        hits = self.index.search_vector(self._encode_query(query), k=k + len(self.index.dead))
        corpus_ids = self.index.corpus_ids
        return [
            (corpus_ids[i], float(score))
            for i, score in hits
            if 0 <= i < len(corpus_ids) and i not in self.index.dead
        ][:k]

    def stats(self) -> dict[str, Any]:
        stats = self.index.stats()
        stats.update({"encoder": self.encoder.name, "device": self.encoder.device})
        return stats

    def search_timed(self, query: str, k: int = 100) -> tuple[list[tuple[str, float]], float]:
        import time as _time

        start = _time.perf_counter()
        hits = self.search(query, k)
        return hits, (_time.perf_counter() - start) * 1000.0
