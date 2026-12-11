"""Dataset loading and caching."""

from __future__ import annotations

from neuralsearch.data.beir import BEIRDataset, download_beir, load_beir

__all__ = ["BEIRDataset", "download_beir", "load_beir"]
