"""Dense retrieval: encoders and vector indexes."""

from __future__ import annotations

from neuralsearch.dense.backends import (
    FlatIndex,
    HnswlibIndex,
    OwnHNSWIndex,
    VectorIndex,
    make_index,
)
from neuralsearch.dense.encoder import Encoder, ModelSpec

__all__ = [
    "Encoder",
    "FlatIndex",
    "HnswlibIndex",
    "ModelSpec",
    "OwnHNSWIndex",
    "VectorIndex",
    "make_index",
]
