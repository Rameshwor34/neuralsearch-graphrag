"""Sentence-transformer encoder: prefixes, batching, fp16 and an embedding cache.

Two model families are wired in because they need different input formatting:

* BGE (``bge-small-en-v1.5``): a query instruction prefix helps retrieval;
  passages are encoded raw. Embeddings are L2-normalised as the model card says.
* E5 (``e5-small-v2``): queries get ``"query: "`` and passages ``"passage: "``.

Getting these prefixes wrong silently costs several nDCG points, so they live in
one table and are applied in one place.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from neuralsearch import settings as cfg
from neuralsearch.config import CACHE_DIR
from neuralsearch.models import pinned_revision, resolved_revision

logger = logging.getLogger(__name__)

#: Bumped when the cache's metadata layout changes.
CACHE_FORMAT = 1

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class ModelSpec:
    """An embedding model and the text prefixes it expects."""

    hf_name: str
    dim: int
    query_prefix: str = ""
    passage_prefix: str = ""
    normalize: bool = True
    max_length: int = 512

    @property
    def short_name(self) -> str:
        return self.hf_name.split("/")[-1]


SPECS: dict[str, ModelSpec] = {
    "bge-small-en-v1.5": ModelSpec(
        hf_name="BAAI/bge-small-en-v1.5", dim=384, query_prefix=BGE_QUERY_INSTRUCTION
    ),
    "e5-small-v2": ModelSpec(
        hf_name="intfloat/e5-small-v2", dim=384, query_prefix="query: ", passage_prefix="passage: "
    ),
    "bge-base-en-v1.5": ModelSpec(
        hf_name="BAAI/bge-base-en-v1.5", dim=768, query_prefix=BGE_QUERY_INSTRUCTION
    ),
    "bge-large-en-v1.5": ModelSpec(
        hf_name="BAAI/bge-large-en-v1.5", dim=1024, query_prefix=BGE_QUERY_INSTRUCTION
    ),
    "e5-base-v2": ModelSpec(
        hf_name="intfloat/e5-base-v2", dim=768, query_prefix="query: ", passage_prefix="passage: "
    ),
    "e5-large-v2": ModelSpec(
        hf_name="intfloat/e5-large-v2",
        dim=1024,
        query_prefix="query: ",
        passage_prefix="passage: ",
    ),
    # About 100 languages, including Nepali, Hindi, Chinese and Arabic; a
    # query in one language finds passages in another.
    "multilingual-e5-small": ModelSpec(
        hf_name="intfloat/multilingual-e5-small",
        dim=384,
        query_prefix="query: ",
        passage_prefix="passage: ",
    ),
}


def resolve_spec(model: str) -> ModelSpec:
    """Accept a short alias, a full HF name or a ``ModelSpec``."""
    if isinstance(model, ModelSpec):
        return model
    if model in SPECS:
        return SPECS[model]
    return ModelSpec(hf_name=model, dim=384, normalize=True)


#: Loaded models, shared by every Encoder with the same settings, so serving
#: several collections loads each model once.
_MODELS: dict[tuple[Any, ...], Any] = {}
_MODELS_LOCK = threading.Lock()


class Encoder:
    """Lazily-loaded sentence-transformer with fp16 on GPU and a disk cache."""

    def __init__(
        self,
        model: str = "bge-small-en-v1.5",
        device: str = "auto",
        fp16: bool | None = None,
        batch_size: int = 32,
        max_length: int | None = None,
        cache_dir: Path | None = None,
        show_progress: bool = True,
        revision: str | None = None,
    ) -> None:
        self.spec = resolve_spec(model)
        # A pinned commit by default (see neuralsearch.models); "main" follows
        # the upstream branch.
        self.revision = (
            revision
            or cfg.value("NEURALSEARCH_MODEL_REVISION")
            or pinned_revision(self.spec.hf_name)
        )
        self._device_arg = device
        self._batch_size = batch_size
        self._max_length = max_length or self.spec.max_length
        self._cache_dir = Path(cache_dir or CACHE_DIR / "embeddings")
        self._show_progress = show_progress
        self._model: Any = None
        self._device: str | None = None
        self._fp16 = fp16

    # ------------------------------------------------------------------ setup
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
    def fp16(self) -> bool:
        if self._fp16 is None:
            self._fp16 = self.device == "cuda"
        return self._fp16

    @property
    def model(self) -> Any:
        if self._model is None:
            key = (self.spec.hf_name, self.revision, self.device, self._max_length, self.fp16)
            with _MODELS_LOCK:
                model = _MODELS.get(key)
                if model is None:
                    from sentence_transformers import SentenceTransformer

                    model = SentenceTransformer(
                        self.spec.hf_name, device=self.device, revision=self.revision
                    )
                    model.max_seq_length = self._max_length
                    if self.fp16:
                        model.half()
                    model.eval()
                    _MODELS[key] = model
            self._model = model
        return self._model

    @property
    def dim(self) -> int:
        return self.spec.dim

    @property
    def name(self) -> str:
        return self.spec.short_name

    # --------------------------------------------------------------- encoding
    def _encode(self, texts: Sequence[str], prefix: str, batch_size: int | None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        prepared = [prefix + text if prefix else text for text in texts]
        vectors = self.model.encode(
            prepared,
            batch_size=batch_size or self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.spec.normalize,
            show_progress_bar=self._show_progress and len(prepared) > 1000,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_queries(self, queries: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        return self._encode(queries, self.spec.query_prefix, batch_size)

    def encode_passages(self, passages: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        return self._encode(passages, self.spec.passage_prefix, batch_size)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_queries([query])[0]

    # ------------------------------------------------------------------ cache
    def cache_path(self, dataset: str, kind: str = "corpus") -> Path:
        safe = dataset.replace("/", "_")
        return self._cache_dir / self.spec.short_name / f"{safe}.{kind}.npy"

    def cache_fingerprint(self, texts: Sequence[str]) -> dict[str, Any]:
        """Everything the cached vectors depend on: model, revision, inputs."""
        digest = hashlib.sha256()
        for text in texts:
            digest.update(text.encode("utf-8"))
            digest.update(b"\x00")
        revision = resolved_revision(self.spec.hf_name, self.revision)
        if revision.startswith("unresolved:"):
            _ = self.model  # download it, so the commit it resolved to is known
            revision = resolved_revision(self.spec.hf_name, self.revision)
        return {
            "format": CACHE_FORMAT,
            "model": self.spec.hf_name,
            "revision": revision,
            "passage_prefix": self.spec.passage_prefix,
            "normalize": self.spec.normalize,
            "max_length": self._max_length,
            "count": len(texts),
            "dim": self.dim,
            "corpus_sha256": digest.hexdigest(),
        }

    def encode_corpus_cached(
        self,
        dataset: str,
        texts: Iterable[str],
        expected_count: int | None = None,
        force: bool = False,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Encode a corpus once and reuse the ``.npy`` file afterwards.

        A ``.json`` file next to the vectors records the model, its revision,
        the input settings and a sha256 of every passage. The cache is used only
        when all of them match, so an edited document, a different model commit
        or a partial file is re-encoded instead of served stale.
        """
        materialised = list(texts)
        if expected_count is not None and len(materialised) != expected_count:
            raise ValueError(f"expected {expected_count} passages, got {len(materialised)}")
        path = self.cache_path(dataset)
        meta_path = path.with_suffix(".json")
        wanted = self.cache_fingerprint(materialised)
        if path.exists() and not force:
            reason = self._cache_mismatch(path, meta_path, wanted)
            if reason is None:
                cached = np.load(path, mmap_mode="r", allow_pickle=False)
                return np.asarray(cached, dtype=np.float32)
            logger.info("re-encoding %s: %s", dataset, reason)

        vectors = self.encode_passages(materialised, batch_size=batch_size)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Vectors first, then the metadata that vouches for them, each written
        # whole: a crash in between leaves no metadata, so nothing stale is used.
        meta_path.unlink(missing_ok=True)
        tmp = path.with_name(path.name + ".tmp.npy")
        np.save(tmp, vectors)
        os.replace(tmp, path)
        meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
        meta_tmp.write_text(json.dumps(wanted, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(meta_tmp, meta_path)
        path.with_suffix(".sha").unlink(missing_ok=True)  # the old, weaker marker
        return vectors

    # ----------------------------------------------------------------- resume
    def encode_corpus_resumable(
        self,
        dataset: str,
        texts: Sequence[str],
        batch_size: int = 256,
        force: bool = False,
    ) -> np.ndarray:
        """Encode a corpus in checkpointed batches so a long run can resume.

        FiQA-scale corpora (57k+ passages at a few docs per second on CPU) take
        hours to encode. Instead of one all-or-nothing ``.npy``, this splits the
        corpus into batches, writes one ``.npy`` per batch as it finishes, and
        records progress in a manifest next to them. Re-running skips every
        complete batch, so an interrupted run picks up exactly where it left
        off. A changed corpus, model, revision or settings invalidates the whole
        checkpoint and forces a fresh encode.

        Returns the full ``(count, dim)`` matrix, in corpus order.
        """
        materialised = list(texts)
        total = len(materialised)
        if total == 0:
            return np.zeros((0, self.dim), dtype=np.float32)

        wanted = self.cache_fingerprint(materialised)
        n_batches = math.ceil(total / batch_size)
        base = self.cache_path(dataset)
        ckpt_dir = base.parent / f"{base.stem}_ckpt"
        manifest_path = ckpt_dir / "manifest.json"

        complete: set[int] = set()
        if not force and manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest.get("fingerprint") == wanted:
                    complete = {int(i) for i in manifest.get("complete_batches", [])}
            except (OSError, json.JSONDecodeError):
                complete = set()

        batches: list[np.ndarray | None] = [None] * n_batches
        for i in range(n_batches):
            batch_path = ckpt_dir / f"batch_{i:06d}.npy"
            if i in complete and batch_path.exists():
                batches[i] = np.load(batch_path, mmap_mode="r", allow_pickle=False)
                continue
            start = i * batch_size
            end = min(start + batch_size, total)
            batch_vecs = self.encode_passages(materialised[start:end])
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            tmp = batch_path.with_name(f"batch_{i:06d}.tmp.npy")
            np.save(tmp, batch_vecs)
            os.replace(tmp, batch_path)
            batches[i] = batch_vecs
            complete.add(i)
            manifest = {
                "format": CACHE_FORMAT,
                "model": self.spec.hf_name,
                "revision": wanted["revision"],
                "count": total,
                "dim": self.dim,
                "passage_prefix": self.spec.passage_prefix,
                "normalize": self.spec.normalize,
                "max_length": self._max_length,
                "batch_size": batch_size,
                "corpus_sha256": wanted["corpus_sha256"],
                "fingerprint": wanted,
                "complete_batches": sorted(complete),
                "n_batches": n_batches,
            }
            tmp_m = manifest_path.with_name(manifest_path.name + ".tmp")
            tmp_m.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp_m, manifest_path)

        if any(batch is None for batch in batches):
            missing = [i for i, batch in enumerate(batches) if batch is None]
            raise RuntimeError(f"batches {missing} were not encoded")
        return np.vstack(batches)  # type: ignore[arg-type]

    @staticmethod
    def _cache_mismatch(path: Path, meta_path: Path, wanted: dict[str, Any]) -> str | None:
        """Why the cached vectors cannot be used, or ``None`` when they can."""
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return "no metadata next to the cached vectors (cache from an older version)"
        except (OSError, json.JSONDecodeError) as exc:
            return f"unreadable cache metadata ({exc})"
        changed = sorted(k for k in wanted if meta.get(k) != wanted[k])
        if changed:
            return "changed since the cache was built: " + ", ".join(changed)
        try:
            cached = np.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as exc:
            return f"unreadable vectors ({exc})"
        if cached.shape != (wanted["count"], wanted["dim"]):
            return (
                f"vector file has shape {cached.shape}, expected {(wanted['count'], wanted['dim'])}"
            )
        return None
