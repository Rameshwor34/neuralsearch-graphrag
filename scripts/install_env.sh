#!/usr/bin/env bash
# Install the Python environment for NeuralSearch.
#
# Default: CPU PyTorch (works everywhere, ~250 MB download).
# GPU:     TORCH_INDEX=https://download.pytorch.org/whl/cu128 ./scripts/install_env.sh
#          (2.7 GB; required for Blackwell / RTX 50-series sm_120 kernels)
set -x
cd "$(dirname "$0")/.." || exit 1

PY=".venv/Scripts/python.exe"
if [ ! -x "$PY" ]; then
  python -m venv .venv || exit 1
fi

"$PY" -m pip install -U pip setuptools wheel

if [ -n "$TORCH_INDEX" ]; then
  "$PY" -m pip install torch --index-url "$TORCH_INDEX"
else
  "$PY" -m pip install torch
fi

"$PY" -m pip install \
  numpy scipy pandas scikit-learn tqdm pyyaml requests matplotlib \
  sentence-transformers transformers \
  faiss-cpu hnswlib \
  spacy networkx \
  fastapi "uvicorn[standard]" pydantic python-multipart httpx orjson \
  pytest pytest-cov hypothesis rank_bm25 \
  ruff mypy types-requests types-PyYAML \
  pybind11 cmake ninja

"$PY" -m pip install -e . || echo "EDITABLE_INSTALL_FAILED"

echo "INSTALL_DONE"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
