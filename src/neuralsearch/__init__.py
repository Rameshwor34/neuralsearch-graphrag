"""NeuralSearch: measured retrieval stack built from parts."""

from __future__ import annotations

from neuralsearch.client import NeuralSearchClient, NeuralSearchError
from neuralsearch.experiment import Experiment, ExperimentRegistry

__version__ = "0.1.0"

__all__ = [
    "Experiment",
    "ExperimentRegistry",
    "NeuralSearchClient",
    "NeuralSearchError",
    "__version__",
]
