# Progress Log

Project: NeuralSearch + GraphRAG Retrieval Stack
Repo: https://github.com/Rameshwor34/neuralsearch-graphrag
Started: 2026-12-11

## Milestone table

| ID | Milestone | Status | Notes |
|----|-----------|--------|-------|
| M1 | BM25 + dense baselines on BEIR SciFact / FiQA | code written | results pending the first benchmark run |
| M2 | Hybrid RRF + cross-encoder rerank, ablation table | code written | ablation sweep in `benchmarks/run_benchmark.py --ablation` |
| M3 | Own HNSW (Python, then C++) vs hnswlib | code written | C++ build needs MSVC (installing) |
| M4 | GraphRAG: entities, communities, multi-hop retrieval | code written | HotpotQA subset script ready |
| M5 | FastAPI service, demo UI, write-up | code written | write-up pending real numbers |

## Current task

Environment install and the first green test run.

## Blockers

1. Network is slow. The CUDA 12.8 PyTorch wheel is 2.75 GB and downloaded at
   about 2 MB/min; the install was switched to CPU PyTorch so the whole stack can
   run. GPU path stays available with
   `TORCH_INDEX=https://download.pytorch.org/whl/cu128 ./scripts/install_env.sh`.
2. MSVC Build Tools are installing through winget in the background for the M3
   C++ core. Until it finishes, the Python HNSW is the active backend.

## Decisions

- CPU PyTorch for this run; encoder and reranker still run at usable speed on the
  i7-13500HX. This is recorded in `docs/ASSUMPTIONS.md`.
- Graph mode limited to SciFact and the multi-hop subsets: a 57k-passage entity
  graph on FiQA costs minutes and the questions are single-hop.

## Environment notes

- Windows 11, Git Bash for tooling.
- Desktop resolves to `C:\Users\LENOVO\Desktop` (not OneDrive redirected).
- git 2.56.0, gh 2.106.0 (authenticated as `Rameshwor34`), Python 3.12.10.
- CMake and MSVC: installing. `pip install cmake` succeeds; the compiler is the
  remaining piece.
