"""Dataset loading and caching."""

from __future__ import annotations

from neuralsearch.data.beir import BEIRDataset, download_beir, load_beir
from neuralsearch.data.corpus import CorpusError, load_documents

__all__ = ["BEIRDataset", "CorpusError", "download_beir", "load_beir", "load_documents"]
