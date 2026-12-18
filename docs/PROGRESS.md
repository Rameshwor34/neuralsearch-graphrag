# Progress Log

Project: NeuralSearch + GraphRAG Retrieval Stack
Repo: https://github.com/Rameshwor34/neuralsearch-graphrag
Started: 2026-12-11
Released: v1.0, 2026-12-11
Updated: 2026-12-13 (parallel C++ HNSW build at 1.6x hnswlib)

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

Word-form test (`results/scifact/coverage_stemming.json`): the Snowball English
stemmer would answer 16 of the 36 refusals and lift mean coverage from 0.6975 to
0.7648, but answered citation precision falls from 0.625 to 0.606 (newly
answered queries average 0.3125; held-out test half 0.6316 to 0.6286). The
whole-word matcher stays unchanged; see `docs/EVALUATION.md` section 8.

ShopAssist catalogue (240 products, 240 queries): Chroma default equivalent
0.3743 nDCG@10 at 389 ms p95; best replacement 0.4061 at 2367 ms p95; BM25 alone
0.4039 at 3.4 ms.

HNSW sweep, SciFact, 60 queries, `M=32`, `efConstruction=200`, exact flat truth:

| Backend | recall@10 / qps at ef=10 | at ef=80 | at ef=160 | build (s) |
|---|---|---|---|---|
| own-hnsw-cpp | 0.9650 / 5259 | 1.0000 / 1600 | 1.0000 / 1074 | 1.1 |
| own-hnsw-python | 0.9667 / 292 | 1.0000 / 89 | 1.0000 / 55 | 261.0 |
| hnswlib | 0.9100 / 4254 | 0.9967 / 1522 | 1.0000 / 1189 | 0.7 |
| faiss-hnsw | 0.9117 / 4304 | 0.9983 / 1731 | 1.0000 / 957 | 1.1 |

Regression check for the T3b changes: the Python core is untouched, yet its
query rate in this sweep fell from 1731 to 292 qps at `ef=10`, and hnswlib's
recall at `ef=10` moved from 0.9233 to 0.9100. This sweep therefore ran on a
slower machine state than the one above it. Read the rows within one run, and
use the build times (which come from the same process as each row) rather than
comparing query rates across runs.

## T3: parallel C++ HNSW build (2026-12-13)

Profile first. `scripts/profile_hnsw_build.py` builds a standalone binary
(`cpp/hnsw/profile_main.cpp`) with the same CMake toolchain and flags, and
counts every distance evaluation with cycles spent in them. The SciFact-sized
synthetic build (5183 x 384, `M=32`, `efConstruction=200`) makes 105,569,534
distance evaluations and spends 23.0 s of 30.4 s inside them: 76 % of the
build. The rest is link bookkeeping. Distance work is per node, so the insert
batch now runs on several threads.

Real SciFact vectors, same machine, 3 runs, median (a one-off A/B script that
is not kept in the repository; the old core was built from the previous commit):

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
against 0.68–0.77 s across runs), so the roadmap's 2x target was not met at this
point. Section T3b closes it.

Not measured: ThreadSanitizer. MSVC does not ship TSan, so the locking is
checked by the parity and recall tests, not by a race detector.

## T3b: closing the gap to hnswlib (2026-12-13)

The profiler now reads a `.npy` matrix, so it runs on the real cached SciFact
vectors instead of uniform random ones (`python
scripts/profile_hnsw_build.py --real`). It also splits the distance work into
four phases: upper-layer descent, linking search, new-node select, and
neighbour re-prune. One thread, 5183 x 384, `M=32`, `efConstruction=200`
(`results/scifact/hnsw_profile_real.json`):

| | before | after |
|---|---|---|
| Distance evaluations | 35.08 M (6769 per vector) | 25.29 M (4879 per vector) |
| Time inside them | 7.33 s | 3.90 s |
| ... re-prune share | 4.55 s, 70 % of the evaluations | 2.02 s, 58 % |
| Build, one thread, counters on | 11.40 s | 6.22 s |

Four changes, each aimed at a number above:

1. The dot product used one AVX2 accumulator. One dependent FMA chain costs
   4 cycles an add, so the 384-dim dot was latency-bound. Four accumulators
   remove the chain.
2. Every search allocated a visited array of n bytes, two priority queues and,
   on the parallel path, a copy of each visited node's link list. All three now
   live in thread-local scratch: the visited array is a stamp per node with an
   epoch number, the heaps are reused, and the lock is held only long enough to
   copy the list into a reused buffer.
3. Link lists are kept sorted by distance, with the distance stored next to the
   node id (12 bytes a link). The re-prune then needs no distance it does not
   already have, and a full list is examined only when the new node is closer
   than the list's farthest link, the same test hnswlib makes. The forward link
   is still written either way, so every node stays reachable. This is the
   change that cuts the evaluation count.
4. Lock stripes went from 64 to 512 (about 10 nodes a lock on SciFact), and the
   profiling phase tag became thread-local: it was a shared int that every
   worker wrote.

Real SciFact vectors, 5 builds each, interleaved in one process so machine drift
hits both (`C:/Users/LENOVO/AppData/Local/Temp/ns_ab_check.py`, temporary):

| Core | Build median (s) | Runs (s) | Recall@10, ef=10 | Recall@10, ef=80 |
|---|---|---|---|---|
| own-hnsw-cpp, all threads | 1.021 | 1.021 / 0.948 / 1.091 / 1.007 / 1.038 | 0.9633–0.9683 | 0.9950–1.0000 |
| hnswlib | 0.654 | 0.630 / 0.654 / 0.681 / 0.632 / 0.728 | 0.9183 | 0.9967 |

That is 1.56x hnswlib, inside the 2x target. Before T3b the same comparison was
2.1 s against 0.68–0.77 s, about 2.8x.

Recall did not move. One thread still gives 0.9650 / 1.0000 and the same 267,905
links, so that graph is unchanged by the new link storage and the prune skip.
The parallel build is not deterministic; over 6 builds its median is
0.9667 / 1.0000, range 0.9633–0.9683 at `ef=10` and 0.9950–1.0000 at `ef=80`.
The 0.003 gap to the sequential build is the same one T3 recorded.

Synthetic thread sweep after T3b (`results/scifact/hnsw_profile_sweep.json`):

| Threads | Median (s) | Spread (s) | Speedup | Recall@10 |
|---|---|---|---|---|
| 1 | 11.40 | 0.44 | 1.0x | 1.000 |
| 2 | 4.13 | 0.11 | 2.76x | 0.998 |
| 4 | 2.74 | 0.12 | 4.16x | 0.998 |
| 8 | 1.91 | 0.07 | 5.98x | 1.000 |
| all (20) | 2.04 | 0.09 | 5.58x | 0.992 |

On this corpus the all-thread setting is slower than 8 threads: the uniform
random vectors make every insert search much further, so the workers queue on
the link locks. Peak RSS during the all-thread build is 58.5 MB, +13.5 MB over
the idle process (`hnsw_profile_ram.json`).

### Real-vector thread sweep (2026-12-15)

The synthetic corpus overstates lock contention, so the sweep was repeated on
the cached SciFact vectors: five interleaved runs at 1, 8 and all 20 threads
(`python scripts/profile_hnsw_build.py --real-sweep`,
`results/scifact/hnsw_profile_real_threads.json`):

| Threads | Median (s) | Spread (s) | Speedup | Recall@10 |
|---|---|---|---|---|
| 1 | 1.135 | 0.285 | 1.0x | 1.000 |
| 8 | 0.173 | 0.009 | 6.56x | 0.998 |
| all (20) | 0.127 | 0.016 | 8.94x | 0.998 |

Every `threads=1` build kept 267,905 links. Parallel builds landed between
266,911 and 267,263 links because insert order is not deterministic; recall
moved by 0.002, well inside the 0.05 parity tolerance. All 20 threads beat 8 on
real vectors, so the default stays at the hardware concurrency. An 8-thread cap
would make the real build 36 % slower.

### Pruning outside the node lock (2026-12-15)

The re-prune used to run inside the neighbour's node lock, so every heuristic
comparison blocked any other worker touching that node. It now copies the list
under the lock, runs the heuristic outside it, and commits only if the list is
still equal to the snapshot. If another thread changed the list, the new
contents are snapshotted and the prune is retried; after three collisions it
falls back to the old in-lock prune. No update can be lost because assignment
only happens on an exact match. `threads=1` does not take this path, so its
graph, link count (267,905) and recall are unchanged, and the distance
evaluation count at one thread stays at 25.29 M: the candidate list was already
capped at existing links plus the new link, the same bound hnswlib uses, so the
win is lock hold time rather than fewer dots.

The same real-vector sweep before the change
(`results/scifact/hnsw_profile_real_threads_before_lock_prune.json`) recorded
0.180 s at 8 threads and 0.132 s at all; after it, 0.173 s and 0.127 s, about
4 % faster at both settings, with recall unchanged. MSVC has no
ThreadSanitizer, so this is backed by the parity, determinism and link-count
tests, not a race detector.

The extension now exposes `adjacency()` and `graph_digest()`. Tests pin two
`threads=1` builds to the same digest, not only the same link count, and require
the parallel graph to keep at least 0.60 of the sequential directed links; five
measured runs kept 0.672–0.678.

The SciFact sweep (`results/scifact/hnsw_sweep.json`) gives own-hnsw-cpp a build
of 1.1 s against 0.66 s for hnswlib, and recall 0.9650 / 1.0000 at `ef` 10/80,
unchanged. Search speed did not regress: an isolated 60-query timing gives
106 microseconds a query at `ef=10` for the new core against 177 for the old one
(`C:/Users/LENOVO/AppData/Local/Temp/ns_search_time.py`, temporary), with hnswlib
between them at 113–208 depending on run.

## Graph extractor comparison (2026-12-15)

`en_core_web_sm` was installed and the graph extractor made selectable.
`benchmarks/compare_graph_extractors.py` evaluated SciFact with three extractors
on the same hybrid+PPR settings (`results/scifact/graph_extractor_comparison.json`):

| Extractor | Entities | Edges | Build (s) | nDCG@10 | Recall@100 |
|---|---|---|---|---|---|
| regex | 39,961 | 74,317 | 4.9 | 0.7028 | 0.9617 |
| blank (default) | 39,961 | 74,317 | 23.8 | 0.7028 | 0.9617 |
| spacy (`en_core_web_sm`) | 89,723 | 162,775 | 601.1 | 0.7038 | 0.9617 |

The blank and regex paths extract the same phrases because a blank spaCy pipeline
has neither parser nor NER. The model more than doubles entities and edges, adds
0.001 nDCG@10, leaves Recall@100 unchanged, and is about 25x slower to build
than blank (roughly 1.9 hours for FiQA's 57,638 passages). `BenchmarkRunner.graph`
therefore defaults to `blank` and accepts an `extractor=` override
(`--graph-extractor` on the CLI); cache files are keyed by resolved backend and
model. The recorded SciFact graph numbers stay reproducible with or without the
model installed.

## Query-type routing (2026-12-15)

`RouterRetriever` (`neuralsearch.hybrid.router`) searches hybrid once and pays
for graph expansion only when the top-2 hybrid scores are within 2 % of the top
score (`results/query_routing.json`, `benchmarks/evaluate_routing.py`). The three
modes ran interleaved over the same queries with one retriever per mode so each
paid its own query encoding; latency columns below are from that run only.

| Dataset | Config | nDCG@10 | Recall@100 | mean (ms) | p95 (ms) | graph routed |
|---|---|---|---|---|---|---|
| SciFact | hybrid-rrf | 0.7009 | 0.9617 | 214.0 | 455.4 | 0.00% |
| SciFact | graph-hybrid-ppr | 0.7028 | 0.9617 | 406.8 | 722.0 | 100.00% |
| SciFact | router-relative-margin | 0.7048 | 0.9617 | 283.2 | 625.0 | 34.67% |
| HotpotQA-mini | hybrid-rrf | 0.8259 | 0.9880 | 153.2 | 330.3 | 0.00% |
| HotpotQA-mini | graph-hybrid-ppr | 0.8273 | 0.9960 | 261.5 | 400.0 | 100.00% |
| HotpotQA-mini | router-relative-margin | 0.8294 | 0.9920 | 205.5 | 379.7 | 49.60% |

On HotpotQA the router also reaches SF@10 0.936 against 0.932 for hybrid and
0.934 for graph. The threshold is not a knife edge: values from 0.002 to 0.05
all beat always-graph nDCG@10 on both sets while routing 8–93 % of queries.
Question-word, token-count and entity-count features barely correlated with the
per-query graph nDCG delta (|r| <= 0.12); the relative margin was the only signal
that survived the check. The absolute gains are small and these are proxy sets
for single-hop and multi-hop, so the router is a measured module, not a default
mode.

## Learned sparse retrieval (SPLADE) fusion (2026-12-15)

`neuralsearch.lexical.splade` adds a SPLADE-style encoder (masked-LM logits,
ReLU, `log1p`, max over tokens), a CSR corpus cache keyed by model and
max-length, and a sparse dot-product retriever. `benchmarks/evaluate_splade.py`
ran seven modes interleaved on the same SciFact queries with
`naver/splade_v2_distil`, 256 tokens, batch 32 and 20 CPU threads
(`results/scifact/splade_comparison.json`). The SPLADE corpus took 2525 s to
encode: 2,016,960 nonzeros, 389 terms per document, 16.2 MB.

| Config | nDCG@10 | Recall@100 | MRR@10 | mean (ms) | p95 (ms) |
|---|---|---|---|---|---|
| bm25 | 0.6611 | 0.8852 | 0.6304 | 2.0 | 3.4 |
| dense-flat | 0.7127 | 0.9417 | 0.6822 | 104.7 | 130.1 |
| hybrid-rrf | 0.7009 | 0.9617 | 0.6657 | 106.8 | 134.3 |
| splade | 0.6925 | 0.9203 | 0.6705 | 136.0 | 179.1 |
| hybrid-splade-rrf | 0.7183 | 0.9683 | 0.6886 | 240.3 | 305.5 |
| dense-splade-rrf | 0.7192 | 0.9450 | 0.6879 | 239.7 | 301.6 |
| bm25-splade-rrf | 0.6839 | 0.9537 | 0.6572 | 139.8 | 180.8 |

SPLADE alone trails dense, but the fusion rows clear the previous best 0.7127
in point estimate. A paired bootstrap over the 300 queries says how much of that
is resolved: hybrid+SPLADE gains +0.0174 nDCG@10 over hybrid (95 % CI
0.0033–0.0321; 48 wins, 20 losses, 232 ties), while hybrid+SPLADE vs dense is
+0.0056 (CI −0.0220–0.0337) and dense+SPLADE vs dense is +0.0065 (CI
−0.0155–0.0280). The dense comparisons include zero, so the new point estimate
is not proven better than dense on this sample. Equal weights were near the best
in the sweep (hybrid SPLADE weight 0.5–1.0 gives 0.7164–0.7183; a post-hoc dense
weight of 0.5 gives 0.7207), so no tuned weight is shipped. The module is
optional and not an API default; the cost is 42 minutes of CPU encoding and about
2.3x dense mean query latency.

## Incremental graph updates (2026-12-18)

The graph's incremental add/remove path used to keep the weights and document
frequencies computed at build time, so its edges disagreed with a rebuild as
soon as a shared entity gained or lost a passage. `EntityPassageGraph` now
caches the entity counts of every passage (`passage_entities`, including
entities that are currently too rare or too common to keep), and one builder
(`_assemble_graph`) derives document frequencies, the kept set, edge weights,
isolated passages and dropped-entity counts from those counts for both a cold
build and an incremental change. `add_passages` extracts only the new passages;
`remove_passages` drops their cached counts and texts; both rebuild the small
networkx object in place.

`benchmarks/evaluate_graph_incremental.py` on SciFact (blank extractor, 300
queries, BM25 seeds, `results/scifact/graph_incremental.json`) built the graph
for all but the last three passages, then added those 3 (103 structural entries
changed, 0.0862 %), removed 5 from the middle (137 entries, 0.1147 %) and
replaced 2 via single-pass `update_passages` with edited text (5 structural
entries, 0.0042 %; 3 shared edges reweighted). The final 5,178-passage graph
matched a cold rebuild on every check:

| Check | Result |
|---|---|
| Nodes / edges | 45,100 / 74,229, identical |
| Edge weights | identical, max delta 0.0 |
| `entity_doc_freq`, dropped entities, texts | identical (0 dropped) |
| Graph rankings (`top-10`, `top-100`) | 300 / 300 queries identical |
| nDCG@10 / Recall@100 (graph, BM25 seeds) | 0.6581 / 0.8863 incrementally and on rebuild |
| Structural entry-change ratio (add / remove / replace) | 0.0862 % / 0.1147 % / 0.0042 % |
| Time: add 3 / remove 5 / replace 2 | 0.231 s / 0.290 s / 0.204 s |
| Cold rebuild time (same machine/run) | 4.384 s |

The cache held 74,229 entity counts over 39,922 distinct entities. The graph
cache format is now version 2 (it stores those counts); version 1 files are
refused with `GraphCacheError` and rebuilt by the loader's caller. `LiveIndex`
now batches removals and uses `update_passages` on replace so multi-document
writes trigger at most one graph rebuild. Tests in
`tests/test_graph_incremental.py` and `tests/test_documents.py` check add,
remove, replace, cap-driven entity drop and revival, isolated passages, random
sequences after every step, `LiveIndex` batch/replay parity, and a
saved/reloaded cache. Every change still costs a walk over all cached passages;
at this corpus size that is 0.20–0.29 s against 4.38 s to rebuild and
re-extract, and title-link graphs (offline multi-hop benchmarks) are not updated
through the documents API.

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
