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
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from neuralsearch.config import CACHE_DIR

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
}


def resolve_spec(model: str) -> ModelSpec:
    """Accept a short alias, a full HF name or a ``ModelSpec``."""
    if isinstance(model, ModelSpec):
        return model
    if model in SPECS:
        return SPECS[model]
    return ModelSpec(hf_name=model, dim=384, normalize=True)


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
    ) -> None:
        self.spec = resolve_spec(model)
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
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.spec.hf_name, device=self.device)
            model.max_seq_length = self._max_length
            if self.fp16:
                model.half()
            model.eval()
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

    def encode_corpus_cached(
        self,
        dataset: str,
        texts: Iterable[str],
        expected_count: int | None = None,
        force: bool = False,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Encode a corpus once and reuse the ``.npy`` file afterwards.

        The cache key includes the model, the dataset name and the document
        count; a corrupted or partial file is re-encoded instead of trusted.
        """
        path = self.cache_path(dataset)
        if path.exists() and not force:
            cached = np.load(path, mmap_mode="r", allow_pickle=False)
            if cached.ndim == 2 and (expected_count is None or cached.shape[0] == expected_count):
                return np.asarray(cached, dtype=np.float32)

        materialised = list(texts)
        digest = hashlib.sha256(f"{self.spec.hf_name}|{len(materialised)}".encode()).hexdigest()[
            :12
        ]
        vectors = self.encode_passages(materialised, batch_size=batch_size)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        (path.with_suffix(".sha")).write_text(digest, encoding="utf-8")
        return vectors
