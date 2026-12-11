#!/usr/bin/env bash
# Bootstrap the Python environment for NeuralSearch.
set -x
cd "C:/Users/LENOVO/Desktop/neuralsearch-graphrag" || exit 1

python -m venv .venv || exit 1
PY=".venv/Scripts/python.exe"

"$PY" -m pip install -U pip setuptools wheel

# CUDA 12.8 build: the RTX 5060 (Blackwell, sm_120) needs cu128 wheels.
"$PY" -m pip install torch --index-url https://download.pytorch.org/whl/cu128 || \
  "$PY" -m pip install torch

"$PY" -m pip install \
  numpy scipy pandas scikit-learn tqdm pyyaml requests matplotlib \
  sentence-transformers transformers datasets \
  faiss-cpu hnswlib \
  spacy networkx \
  fastapi "uvicorn[standard]" pydantic python-multipart httpx orjson \
  pytest pytest-cov hypothesis \
  ruff mypy types-requests types-PyYAML \
  pybind11 cmake ninja

# Optional: BEIR's own evaluator used as a cross-check for our metrics.
"$PY" -m pip install beir || echo "BEIR_INSTALL_FAILED"

echo "INSTALL_DONE"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
