# Progress Log

Project: NeuralSearch + GraphRAG Retrieval Stack
Repo: https://github.com/Rameshwor34/neuralsearch-graphrag
Started: 2026-12-11

## Milestone table

| ID | Milestone | Status | Notes |
|----|-----------|--------|-------|
| M1 | BM25 + dense baselines on BEIR SciFact / FiQA | SciFact done, FiQA BM25 done | numbers in `results/` |
| M2 | Hybrid RRF + cross-encoder rerank, ablation table | hybrid done, rerank running | ablation sweep after the main table |
| M3 | Own HNSW (Python, then C++) vs hnswlib | Python measured, C++ not compiled | own HNSW matches exact recall, 40.8 ms p95 |
| M4 | GraphRAG: entities, communities, multi-hop retrieval | corpus prepared (2477 passages, 250 questions) | run pending |
| M5 | FastAPI service, demo UI, write-up | service + UI done, write-up drafted | numbers to be filled from results |

## Measured so far (SciFact, 300 queries, CPU)

| Config | nDCG@10 | Recall@100 | p95 (ms) |
|---|---|---|---|
| bm25 | 0.6611 | 0.8852 | 2.8 |
| dense-bge-small-flat | 0.7127 | 0.9417 | 121.5 |
| dense-bge-small-hnswlib | 0.7127 | 0.9417 | 116.3 |
| dense-bge-small-own-hnsw | 0.7127 | 0.9417 | 40.8 |
| hybrid-rrf | 0.7009 | 0.9617 | 29.5 |

The hybrid loses nDCG@10 against dense alone on SciFact but wins Recall@100.
That is recorded as a negative result, not hidden.

## Blockers

1. **No C++ compiler.** The MSVC Build Tools download stalled the network and was
   stopped so pip could finish. The Python HNSW is the active backend; the C++
   core is written and has a build script, but it is not compiled in this run.
2. **The BEIR host times out for `requests` but answers `curl`.** Archives are
   fetched with curl into `data/beir/*.zip`; the loader verifies the sha256.
3. **CPU-only.** The CUDA wheel (2.7 GB) was too large for this connection. The
   encoder runs at ~3 docs/s on SciFact text and the cross-encoder at ~2.5 s per
   query at depth 50.

## Decisions

- Rerank depth 50 on SciFact; FiQA gets a smaller depth because CPU cost is
  linear in depth x queries.
- Graph mode on SciFact and the HotpotQA subset; not on FiQA (57k passages and
  single-hop questions).
- `docs/ASSUMPTIONS.md` holds the running list.

## Environment notes

- Windows 11, Git Bash, Python 3.12.10 in `.venv`, torch 2.15.0+cpu.
- 14 logical cores; `torch.set_num_threads(min(16, cpu_count))`.
- git 2.56.0, gh 2.106.0 as `Rameshwor34`.
