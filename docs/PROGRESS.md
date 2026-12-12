# Progress Log

Project: NeuralSearch + GraphRAG Retrieval Stack
Repo: https://github.com/Rameshwor34/neuralsearch-graphrag
Started: 2026-12-11
Released: v1.0, 2026-12-11

## Milestone table

| ID | Milestone | Status | Notes |
|----|-----------|--------|-------|
| M1 | BM25 + dense baselines on BEIR SciFact / FiQA | Done for SciFact, BM25 only for FiQA | FiQA dense stopped: 2.7 docs/s means ~6 h for 57,638 docs. Gap labelled in the README |
| M2 | Hybrid RRF + cross-encoder rerank | Done | Rerank at depth 50 *lost* 0.8 points of nDCG@10 on SciFact; reported as a negative result |
| M3 | Own HNSW (Python, then C++) vs hnswlib | Python done, C++ written but not compiled | Recall 1.0 at `ef=80`; 15-20x slower than hnswlib per query |
| M4 | GraphRAG: entities, communities, multi-hop retrieval | Done | SciFact: +0.002 nDCG, +0.007 R@100 over hybrid. HotpotQA: ties hybrid on supporting-fact recall, wins R@100 |
| M5 | FastAPI service, demo UI, write-up | Done | Write-up: `docs/WRITEUP.md` |

## Measured (all numbers from `results/*.json`)

SciFact, 5,183 documents, 300 test queries, CPU:

| Config | nDCG@10 | Recall@100 | p95 (ms) |
|---|---|---|---|
| bm25 | 0.6611 | 0.8852 | 2.8 |
| dense-bge-small-flat | 0.7127 | 0.9417 | 121.5 |
| dense-bge-small-hnswlib | 0.7127 | 0.9417 | 116.3 |
| dense-bge-small-own-hnsw | 0.7127 | 0.9417 | 40.8 |
| hybrid-rrf | 0.7009 | 0.9617 | 29.5 |
| hybrid-rrf-rerank | 0.6954 | 0.9463 | 11389.3 |
| graph-hybrid-ppr | 0.7030 | 0.9683 | 406.9 |

HotpotQA subset (2,477 passages, 250 questions), supporting-fact recall:

| Config | SF@2 | SF@10 | Recall@100 |
|---|---|---|---|
| bm25 | 0.550 | 0.854 | 0.9680 |
| hybrid-rrf | 0.626 | 0.932 | 0.9880 |
| graph-hybrid-ppr | 0.626 | 0.932 | 0.9960 |

ShopAssist catalogue (240 products, 240 queries): Chroma default equivalent
0.3743 nDCG@10 at 389 ms p95; best replacement 0.4061 at 2367 ms p95; BM25 alone
0.4039 at 3.4 ms.

## Negative results, recorded on purpose

1. Hybrid RRF loses nDCG@10 against dense alone on SciFact (0.7009 vs 0.7127)
   and wins only Recall@100.
2. The cross-encoder lowers both nDCG@10 and Recall@100 on SciFact. Domain
   mismatch with MS MARCO web data is the likely cause.
3. Graph mode does not beat dense on nDCG anywhere, and only edges out hybrid on
   Recall@100. On the small HotpotQA subset it gains nothing on top-10 recall.
4. Dense and hybrid are slower than BM25 on the small product catalogue, because
   query encoding dominates on CPU.

## Blockers

1. **No C++ compiler.** MSVC Build Tools download stalled the network and was
   stopped. The Python HNSW is the active backend; the C++ core is written and
   has a build script, but is not compiled in this run.
2. **The BEIR host times out for `requests` but answers `curl`.** Archives are
   fetched with curl into `data/beir/*.zip`; the loader verifies the sha256.
3. **CPU-only.** The CUDA wheel (2.7 GB) was too large for this connection. The
   encoder runs at ~3 docs/s on SciFact text, 2.7 docs/s on FiQA text.
4. **FiQA dense not run** for the reason above; documented in README,
   `docs/WRITEUP.md` and `docs/ASSUMPTIONS.md` entry 11.

## Environment notes

- Windows 11, Git Bash, Python 3.12.10 in `.venv`, torch 2.15.0+cpu.
- 14 logical cores; `torch.set_num_threads(min(16, cpu_count))`.
- git 2.56.0, gh 2.106.0 as `Rameshwor34`.
