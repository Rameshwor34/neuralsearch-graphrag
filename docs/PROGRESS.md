# Progress Log

Project: NeuralSearch + GraphRAG Retrieval Stack
Repo: https://github.com/Rameshwor34/neuralsearch-graphrag
Started: 2026-12-11
Released: v1.0, 2026-12-11
Updated: 2026-12-12 (C++ core compiled and measured, cited-answer layer, UI)

## Milestone table

| ID | Milestone | Status | Notes |
|----|-----------|--------|-------|
| M1 | BM25 + dense baselines on BEIR SciFact / FiQA | Done for SciFact, BM25 only for FiQA | FiQA dense stopped: 2.7 docs/s means ~6 h for 57,638 docs. Gap labelled in the README |
| M2 | Hybrid RRF + cross-encoder rerank | Done | Rerank at depth 50 *lost* 0.8 points of nDCG@10 on SciFact; reported as a negative result |
| M3 | Own HNSW (Python, then C++) vs hnswlib | Done, both cores | Python: recall 1.0 at `ef=80`, 52 qps. C++ (MSVC, AVX2): recall 1.0 at `ef=80`, 810 qps, within 3 % of hnswlib; build 14.3 s vs 1.5 s |
| M4 | GraphRAG: entities, communities, multi-hop retrieval | Done | SciFact: +0.002 nDCG, +0.007 R@100 over hybrid. HotpotQA: ties hybrid on supporting-fact recall, wins R@100 |
| M5 | FastAPI service, demo UI, write-up | Done | Write-up: `docs/WRITEUP.md` |
| M6 | Cited answer layer (`/answer`, `/communities`) | Done | Extractive default, optional Ollama with marker validation, coverage and refusal; tested in `tests/test_rag.py` |
| M7 | Answer-level evaluation | Done | SciFact, 300 queries, hybrid: 12 % refused, mean citation precision 0.625 after the writer was restricted to the top-ranked passage (0.495 before), relevant doc in evidence for 73 % of queries. Faithfulness not measured and not claimed |

## Measured (all numbers from `results/*.json`)

SciFact, 5,183 documents, 300 test queries, CPU:

| Config | nDCG@10 | Recall@100 | p95 (ms) |
|---|---|---|---|
| bm25 | 0.6611 | 0.8852 | 3.9 |
| dense-bge-small-flat | 0.7127 | 0.9417 | 164.2 |
| dense-bge-small-hnswlib | 0.7127 | 0.9417 | 135.0 |
| dense-bge-small-own-hnsw-cpp | 0.7127 | 0.9417 | 124.4 |
| dense-bge-small-own-hnsw-python | 0.7127 | 0.9417 | 128.1 |
| hybrid-rrf | 0.7009 | 0.9617 | 39.3 |
| hybrid-rrf-rerank | 0.6954 | 0.9463 | 11389.3 |
| graph-hybrid-ppr | 0.7028 | 0.9617 | 364.0 |

HotpotQA subset (2,477 passages, 250 questions), supporting-fact recall:

| Config | SF@2 | SF@10 | Recall@100 |
|---|---|---|---|
| bm25 | 0.550 | 0.854 | 0.9680 |
| hybrid-rrf | 0.626 | 0.932 | 0.9880 |
| graph-hybrid-ppr | 0.626 | 0.934 | 0.9960 |

Answer layer, SciFact, 300 queries, hybrid mode (`results/scifact/answer_eval.json`):
264 answered, 36 refused, mean citation precision 0.625, relevant document in the
evidence for 73.0 % of queries, mean coverage 0.6975, p50 121 ms, p95 163 ms.
A paired bootstrap on the same queries gives +0.114 citation precision for the
top-passage rule over the old spread selection (95 % CI +0.082 to +0.148, 83 wins,
21 losses). Dev/test split and refusal causes: `docs/EVALUATION.md`.

ShopAssist catalogue (240 products, 240 queries): Chroma default equivalent
0.3743 nDCG@10 at 389 ms p95; best replacement 0.4061 at 2367 ms p95; BM25 alone
0.4039 at 3.4 ms.

HNSW sweep, SciFact, 60 queries, `M=32`, `efConstruction=200`, exact flat truth:

| Backend | recall@10 / qps at ef=10 | at ef=80 | at ef=160 | build (s) |
|---|---|---|---|---|
| own-hnsw-cpp | 0.9683 / 17752 | 1.0000 / 5950 | 1.0000 / 3520 | 4.4 |
| own-hnsw-python | 0.9667 / 1731 | 1.0000 / 91 | 1.0000 / 59 | 216.3 |
| hnswlib | 0.9233 / 4335 | 0.9967 / 1394 | 1.0000 / 971 | 0.7 |
| faiss-hnsw | 0.9117 / 4479 | 0.9983 / 1574 | 1.0000 / 847 | 1.7 |

## T3: parallel C++ HNSW build (2026-12-13)

Profile first. `scripts/profile_hnsw_build.py` builds a standalone binary
(`cpp/hnsw/profile_main.cpp`) with the same CMake toolchain and flags, and
counts every distance evaluation with cycles spent in them. The SciFact-sized
synthetic build (5183 x 384, `M=32`, `efConstruction=200`) makes 105,569,534
distance evaluations and spends 23.0 s of 30.4 s inside them: 76 % of the
build. The rest is link bookkeeping. Distance work is per node, so the insert
batch now runs on several threads.

Real SciFact vectors, same machine, 3 runs, median (`scripts/_tmp_ab_check.py`, old
core built from the previous commit):

| Core | Build (s) | Recall@10, ef=10 | Recall@10, ef=80 |
|---|---|---|---|
| old, one thread | 11.71 | 0.9683 (previous sweep) | 1.0000 (previous sweep) |
| new, `threads=1` | 12.1 | 0.9683 | 1.0000 |
| new, all threads (20), row order | 1.95 | 0.9533 | 0.9850 |
| new, all threads (20), level order | 2.1 | 0.9650 | 1.0000 |
| hnswlib | 0.77 | 0.9217 | 0.9967 |

Thread sweep, synthetic corpus, 3 runs each (`results/scifact/hnsw_profile_sweep.json`):

| Threads | Median (s) | Spread (s) | Speedup | Recall@10 |
|---|---|---|---|---|
| 1 | 30.75 | 0.45 | 1.0x | 1.000 |
| 2 | 13.46 | 0.09 | 2.28x | 1.000 |
| 4 | 9.21 | 0.18 | 3.34x | 1.000 |
| 8 | 6.07 | 0.05 | 5.06x | 1.000 |
| all (20) | 4.71 | 0.08 | 6.53x | 0.998 |

Peak RSS during the all-thread build: 57.3 MB, +12.5 MB over the idle process
(`hnsw_profile_ram.json`).

Recall was lost first and then recovered. A node links only up to the highest
layer that exists when it is inserted. In row order, many threads inserted
high-level nodes before any high-level layer existed, so those nodes stood
empty in the upper layers and the graph topped out at 0.9850. The batch now
sorts by level, highest first (ties keep row order), before the workers take
work. Every node then links at all of its levels and the entry point starts at
the batch's top level. Node ids stay `base + row`, so ids, level draws and the
Python parity stay unchanged. Real SciFact recall went from 0.9533/0.9850 to
0.9650/1.0000 at `ef` 10/80, against 0.9683/1.0000 for one thread: a 0.003 gap,
inside the 0.05 parity tolerance. Because the recall is back, the parallel path
stays the default; `threads=1` still reproduces the old graph.

The build is 6.5x faster than before but still about 2.8x hnswlib (2.1 s
against 0.68–0.77 s across runs), so the roadmap's 2x target is not met yet.

Not measured: ThreadSanitizer. MSVC does not ship TSan, so the locking is
checked by the parity and recall tests, not by a race detector.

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

1. ~~No C++ compiler.~~ **Cleared 2026-12-12.** Visual Studio 2022 Build Tools
   (MSVC 19.44) were already installed; `cpp/hnsw/bindings.cpp` had a compile
   error that only shows up on a real build, and that is now fixed. The C++ core
   is the default backend when the extension is importable.
2. **The BEIR host times out for `requests` but answers `curl`.** Archives are
   fetched with curl into `data/beir/*.zip`; the loader verifies the sha256.
3. **CPU-only.** The CUDA wheel (2.7 GB) was too large for this connection. The
   encoder runs at ~3 docs/s on SciFact text, 2.7 docs/s on FiQA text.
4. **FiQA dense not run** for the reason above; documented in README,
   `docs/WRITEUP.md` and `docs/ASSUMPTIONS.md` entry 11.

## Environment notes

- Windows 11, Git Bash, Python 3.12.10 in `.venv`, torch 2.15.0+cpu.
- 20 logical cores; `torch.set_num_threads(min(16, cpu_count))`.
- git 2.56.0, gh 2.106.0 as `Rameshwor34`.
