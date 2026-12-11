"""Pick the HNSW implementation: compiled C++ core when present, else Python.

The C++ extension is optional. Both classes expose ``add_batch``, ``search``,
``stats`` and ``level_histogram``, so benchmarks and the API never branch on
which one is loaded -- they report ``stats()["backend"]`` instead.
"""

from __future__ import annotations

import importlib
from typing import Any

from neuralsearch.hnsw.python_hnsw import HNSW as PythonHNSW


def _load_cpp() -> Any | None:
    for module_name in ("neuralsearch._hnsw_cpp", "_hnsw_cpp"):
        try:
            return importlib.import_module(module_name)
        except ImportError:
            continue
    return None


def available_backends() -> list[str]:
    backends = ["python"]
    if _load_cpp() is not None:
        backends.insert(0, "cpp")
    return backends


def get_hnsw_class(backend: str = "auto") -> type:
    """Return the HNSW class for ``backend`` in {auto, python, cpp}."""
    if backend == "python":
        return PythonHNSW
    if backend == "cpp":
        module = _load_cpp()
        if module is None or not hasattr(module, "HNSW"):
            raise ImportError(
                "the C++ HNSW extension is not built; run `python scripts/build_cpp.py` "
                "or use backend='python'"
            )
        return module.HNSW  # type: ignore[no-any-return]
    if backend == "auto":
        module = _load_cpp()
        if module is not None and hasattr(module, "HNSW"):
            return module.HNSW  # type: ignore[no-any-return]
        return PythonHNSW
    raise ValueError(f"unknown backend {backend!r}; expected auto, python or cpp")
