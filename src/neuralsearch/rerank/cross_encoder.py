"""Cross-encoder reranking with a MiniLM model trained on MS MARCO.

A cross-encoder reads the query and the passage together, so it sees term
interactions a bi-encoder cannot. It is far too slow to run over a whole corpus,
so it only rescores the first ``depth`` candidates from a cheap retriever.

Three things make it cheaper on a CPU, each measured in
``benchmarks/rerank_speed.py``:

* ``quantize=True`` swaps the linear layers for int8 ones
  (``torch.quantization.quantize_dynamic``), the bulk of a transformer's work;
* pairs are scored in order of length, so a batch pads to similar lengths
  instead of to its longest passage;
* ``max_length`` can be cut from 512 to 256 tokens, which halves attention cost
  on long passages.

A cascade (a small reranker over 50 candidates, a large one over the top 20)
is two :class:`~neuralsearch.rerank.retriever.RerankRetriever` objects stacked.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

import numpy as np

from neuralsearch.models import pinned_revision

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


#: Loaded cross-encoders, shared by rerankers with the same settings.
_MODELS: dict[tuple[Any, ...], Any] = {}
_MODELS_LOCK = threading.Lock()


class CrossEncoderReranker:
    """Lazily-loaded cross-encoder that scores query/passage pairs."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        device: str = "auto",
        batch_size: int = 32,
        max_length: int = 512,
        fp16: bool | None = None,
        revision: str | None = None,
        quantize: bool = False,
        sort_by_length: bool = True,
    ) -> None:
        self.model_name = model
        self.revision = revision or pinned_revision(model)
        self.batch_size = batch_size
        self.max_length = max_length
        self._device_arg = device
        self._fp16 = fp16
        self.quantize = quantize
        self.sort_by_length = sort_by_length
        self._model = None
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
    def fp16(self) -> bool:
        if self._fp16 is None:
            self._fp16 = self.device == "cuda"
        return self._fp16

    @property
    def model(self) -> Any:
        if self._model is None:
            key = (self.model_name, self.revision, self.device, self.max_length, self.quantize)
            with _MODELS_LOCK:
                model = _MODELS.get(key)
                if model is None:
                    from sentence_transformers import CrossEncoder

                    model = CrossEncoder(
                        self.model_name,
                        device=self.device,
                        max_length=self.max_length,
                        revision=self.revision,
                    )
                    if self.quantize:
                        model = _quantized(model, self.device)
                    _MODELS[key] = model
            self._model = model
        return self._model

    @property
    def name(self) -> str:
        return self.model_name.split("/")[-1]

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Rerank scores for one query against several passages."""
        if not passages:
            return []
        order = list(range(len(passages)))
        if self.sort_by_length:
            order.sort(key=lambda i: len(passages[i]))
        scores = self.model.predict(
            [(query, passages[i]) for i in order],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        out = np.empty(len(passages), dtype=np.float32)
        out[order] = np.asarray(scores, dtype=np.float32).reshape(-1)
        return out.tolist()

    def stats(self) -> dict[str, object]:
        return {
            "reranker": self.name,
            "device": self.device,
            "fp16": self.fp16,
            "max_length": self.max_length,
            "quantized": self.quantize,
        }


def _quantized(model: Any, device: str) -> Any:
    """Dynamic int8 linear layers; a CPU-only speed-up, so a GPU keeps fp32."""
    if device != "cpu":
        return model
    import torch

    inner = getattr(model, "model", None)
    if inner is None:
        return model
    # Swap the layers in place. Assigning a new ``model.model`` breaks with
    # sentence-transformers 5, where ``model`` is a read-through property and the
    # assignment registers an extra module that receives the tokenizer output.
    torch.quantization.quantize_dynamic(inner, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    return model
