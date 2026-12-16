#!/usr/bin/env bash
# Install the Python environment for NeuralSearch on Linux, macOS or Windows
# (Git Bash). The work is done by scripts/dev.py; this only picks an interpreter.
#
# Default: CPU PyTorch from PyPI.
# GPU:     TORCH_INDEX=https://download.pytorch.org/whl/cu128 ./scripts/install_env.sh
#          (needed for Blackwell / RTX 50-series sm_120 kernels)
# Extras:  EXTRAS=api,test ./scripts/install_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
  if command -v python3 >/dev/null 2>&1; then PYTHON=python3; else PYTHON=python; fi
fi

args=(install --extras "${EXTRAS:-dev,dense,rerank,graph,api,ingest}")
if [ -n "${TORCH_INDEX:-}" ]; then
  args+=(--torch-index "$TORCH_INDEX")
fi
"$PYTHON" scripts/dev.py "${args[@]}"
echo "INSTALL_DONE"
