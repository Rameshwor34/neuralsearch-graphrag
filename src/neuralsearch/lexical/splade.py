"""SPLADE-style learned sparse retrieval.

A masked-language-model head (``naver/splade-cocondenser-ensembledistil`` by
default) scores every vocabulary token at every input position. ReLU, ``log1p``
and a max-pool over positions turn one text into a sparse non-negative vector
over the tokenizer vocabulary:

```
w_j = max_i log(1 + relu(logit_{i, j}))
```

Query and document scores are the dot product of their sparse vectors, so a
CSR document matrix answers a query with one sparse matrix-vector multiply and
the inverted-index semantics stay explicit. The model is optional: torch and
transformers are imported only when the encoder loads its weights.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from neuralsearch.config import CACHE_DIR
from neuralsearch.models import pinned_revision, resolved_revision

logger = logging.getLogger(__name__)

#: Bumped when the cache's metadata layout changes.
CACHE_FORMAT = 1

DEFAULT_SPLADE_MODEL = "naver/splade-cocondenser-ensembledistil"
DEFAULT_SPLADE_MAX_LENGTH = 256


def sparse_rows_to_csr(
    rows: Sequence[dict[int, float] | Sequence[tuple[int, float]]],
    vocab_size: int,
) -> sparse.csr_matrix:
    """Pack per-text ``{term_id: weight}`` mappings into a CSR matrix."""
    row_idx: list[int] = []
    col_idx: list[int] = []
    data: list[float] = []
    for row, entries in enumerate(rows):
        items = entries.items() if isinstance(entries, dict) else entries
        for col, weight in items:
            if not 0 <= int(col) < vocab_size:
                raise ValueError(f"term id {col} outside vocabulary of size {vocab_size}")
            if float(weight) > 0.0:
                row_idx.append(row)
                col_idx.append(int(col))
                data.append(float(weight))
    matrix = sparse.csr_matrix(
        (
            np.asarray(data, dtype=np.float32),
            (np.asarray(row_idx, dtype=np.int32), np.asarray(col_idx, dtype=np.int32)),
        ),
        shape=(len(rows), vocab_size),
    )
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


class SpladeEncoder:
    """Lazily-loaded SPLADE masked-LM encoder with a sparse corpus cache."""

    def __init__(
        self,
        model: str = DEFAULT_SPLADE_MODEL,
        device: str = "auto",
        batch_size: int = 32,
        max_length: int = DEFAULT_SPLADE_MAX_LENGTH,
        cache_dir: Path | None = None,
        show_progress: bool = True,
        threads: int | None = None,
        revision: str | None = None,
    ) -> None:
        self.hf_name = model
        self.revision = revision or pinned_revision(model)
        self._device_arg = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._cache_dir = Path(cache_dir or CACHE_DIR / "splade")
        self._show_progress = show_progress
        self._threads = threads
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str | None = None
        self.last_build_time_s: float = 0.0

    @property
    def short_name(self) -> str:
        return self.hf_name.split("/")[-1]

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

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        if self._threads is not None and self.device == "cpu":
            import torch

            torch.set_num_threads(max(1, int(self._threads)))
        self._tokenizer = AutoTokenizer.from_pretrained(self.hf_name, revision=self.revision)
        model = AutoModelForMaskedLM.from_pretrained(self.hf_name, revision=self.revision)
        model.to(self.device)
        model.eval()
        self._model = model

    @property
    def vocab_size(self) -> int:
        self._load()
        return int(self._model.config.vocab_size)

    def encode_texts(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
        progress: bool = False,
    ) -> sparse.csr_matrix:
        """Encode texts into sparse ``(n_texts, vocab_size)`` weight rows."""
        self._load()
        import torch

        batch = batch_size or self.batch_size
        rows: list[dict[int, float]] = []
        iterator: Iterable[int] = range(0, len(texts), batch)
        if progress and len(texts) > batch:
            from tqdm import tqdm

            iterator = tqdm(iterator, desc="splade", unit="batch", leave=False)
        with torch.inference_mode():
            for start in iterator:
                chunk = list(texts[start : start + batch])
                encoded = self._tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                logits = self._model(**encoded).logits
                activated = torch.log1p(torch.relu(logits))
                activated = activated * encoded["attention_mask"].unsqueeze(-1).to(activated.dtype)
                pooled = activated.max(dim=1).values.float().cpu().numpy()
                for row in pooled:
                    nz = np.flatnonzero(row > 0.0)
                    rows.append({int(i): float(row[i]) for i in nz})
        return sparse_rows_to_csr(rows, self.vocab_size)

    def encode_queries(
        self, queries: Sequence[str], batch_size: int | None = None
    ) -> sparse.csr_matrix:
        return self.encode_texts(queries, batch_size=batch_size)

    def encode_passages(
        self, passages: Sequence[str], batch_size: int | None = None
    ) -> sparse.csr_matrix:
        return self.encode_texts(passages, batch_size=batch_size)

    def encode_query(self, query: str) -> sparse.csr_matrix:
        return self.encode_queries([query])

    # ------------------------------------------------------------------ cache
    def cache_path(self, dataset: str) -> Path:
        safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", self.short_name)
        safe_dataset = re.sub(r"[^A-Za-z0-9._-]+", "_", dataset)
        return self._cache_dir / safe_model / f"{safe_dataset}-ml{self.max_length}.npz"

    def cache_meta_path(self, dataset: str) -> Path:
        return self.cache_path(dataset).with_suffix(".json")

    def cache_fingerprint(self, texts: Sequence[str]) -> dict[str, Any]:
        """What the cached matrix depends on: model, revision, length, inputs."""
        digest = hashlib.sha256()
        for text in texts:
            digest.update(text.encode("utf-8"))
            digest.update(b"\x00")
        return {
            "format": CACHE_FORMAT,
            "model": self.hf_name,
            "revision": resolved_revision(self.hf_name, self.revision),
            "max_length": self.max_length,
            "documents": len(texts),
            "corpus_sha256": digest.hexdigest(),
        }

    def encode_corpus_cached(
        self,
        dataset: str,
        texts: Iterable[str],
        expected_count: int | None = None,
        force: bool = False,
    ) -> sparse.csr_matrix:
        """Encode a corpus once and reuse the ``.npz`` sparse matrix afterwards.

        The ``.json`` next to it records the model, revision, max length and a
        sha256 over the passages; the matrix is reused only when all match.
        """
        materialised = list(texts)
        if expected_count is not None and len(materialised) != expected_count:
            raise ValueError(f"expected {expected_count} passages, got {len(materialised)}")
        path = self.cache_path(dataset)
        meta_path = self.cache_meta_path(dataset)
        if path.exists() and not force:
            # Load the model first only when the cache could still match.
            wanted = self.cache_fingerprint(materialised)
            if wanted["revision"].startswith("unresolved:"):
                self._load()
                wanted = self.cache_fingerprint(materialised)
            cached, meta, reason = self._read_cache(path, meta_path, wanted)
            if cached is not None:
                self.last_build_time_s = float(meta.get("build_time_s", 0.0))
                return cached
            logger.info("re-encoding SPLADE %s: %s", dataset, reason)

        started = time.perf_counter()
        matrix = self.encode_texts(
            materialised, progress=self._show_progress and len(materialised) > 256
        )
        self.last_build_time_s = time.perf_counter() - started
        meta = {
            **self.cache_fingerprint(materialised),
            "nonzeros": int(matrix.nnz),
            "build_time_s": round(self.last_build_time_s, 3),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.unlink(missing_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        sparse.save_npz(tmp, matrix)
        os.replace(tmp, path)
        meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
        meta_tmp.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(meta_tmp, meta_path)
        return matrix

    @staticmethod
    def _read_cache(
        path: Path, meta_path: Path, wanted: dict[str, Any]
    ) -> tuple[sparse.csr_matrix | None, dict[str, Any], str]:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None, {}, "no metadata next to the cached matrix (older cache)"
        except (OSError, ValueError) as exc:
            return None, {}, f"unreadable cache metadata ({exc})"
        changed = sorted(k for k in wanted if meta.get(k) != wanted[k])
        if changed:
            return None, meta, "changed since the cache was built: " + ", ".join(changed)
        try:
            cached = sparse.load_npz(path)
        except (OSError, ValueError) as exc:
            return None, meta, f"unreadable matrix ({exc})"
        if cached.shape[0] != wanted["documents"]:
            return None, meta, f"matrix has {cached.shape[0]} rows, expected {wanted['documents']}"
        return cached.tocsr(), meta, ""


class SpladeRetriever:
    """Sparse dot-product retrieval over cached SPLADE document vectors."""

    name = "splade"

    def __init__(
        self,
        encoder: SpladeEncoder,
        corpus_ids: Sequence[str],
        doc_matrix: sparse.csr_matrix,
        label: str | None = None,
        build_time_s: float = 0.0,
    ) -> None:
        self.encoder = encoder
        self.corpus_ids = list(corpus_ids)
        self.doc_matrix = doc_matrix.tocsr()
        if self.doc_matrix.shape[0] != len(self.corpus_ids):
            raise ValueError("doc_matrix rows must match corpus_ids")
        self.build_time_s = float(build_time_s)
        self._cache: dict[str, sparse.csr_matrix] = {}
        if label:
            self.name = label

    def _encode(self, query: str) -> sparse.csr_matrix:
        cached = self._cache.get(query)
        if cached is None:
            cached = self.encoder.encode_query(query)
            if len(self._cache) < 4096:
                self._cache[query] = cached
        return cached

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        if k <= 0 or not self.corpus_ids:
            return []
        query_vector = self._encode(query)
        scores = np.asarray((self.doc_matrix @ query_vector.T).todense()).ravel()
        positive = np.flatnonzero(scores > 0.0)
        if positive.size == 0:
            return []
        if positive.size > k:
            candidate = positive[np.argpartition(-scores[positive], k - 1)[:k]]
        else:
            candidate = positive
        order = np.argsort(-scores[candidate], kind="stable")
        return [(self.corpus_ids[i], float(scores[i])) for i in candidate[order]]

    def stats(self) -> dict[str, Any]:
        matrix = self.doc_matrix
        size_bytes = int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)
        n_docs = max(matrix.shape[0], 1)
        return {
            "backend": "splade",
            "model": self.encoder.hf_name,
            "device": self.encoder.device,
            "vocab_size": int(matrix.shape[1]),
            "documents": int(matrix.shape[0]),
            "nonzeros": int(matrix.nnz),
            "avg_terms_per_doc": round(matrix.nnz / n_docs, 2),
            "max_length": self.encoder.max_length,
            "build_time_s": round(self.build_time_s, 3),
            "size_bytes": size_bytes,
        }
