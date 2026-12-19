# Handoff: neuralsearch-graphrag, continue from here

Read this top to bottom before you touch anything. It says what is finished,
what is half-finished, and what to do next, in order.

---

## 1. Environment and commands

| Item | Value |
|---|---|
| Repo | `C:/Users/LENOVO/Desktop/neuralsearch-graphrag` (Windows, Git Bash) |
| Branch | `main`, pushed to `origin` (github.com/Rameshwor34/neuralsearch-graphrag) |
| Python | 3.12.10 in `.venv` (`.venv/Scripts/python.exe`) |
| Compiler | MSVC 19.44 (VS 2022 Build Tools) |
| CMake | `C:/Program Files/CMake/bin/cmake.exe` |
| CPU | 20 logical cores, CPU-only (no CUDA wheel, too big to download) |

Build the C++ extension (prints `['cpp', 'python']`, exit 0):

```bash
.venv/Scripts/python.exe scripts/build_cpp.py
```

Gates. All four must pass before any commit:

```bash
.venv/Scripts/python.exe -m ruff check scripts tests src
.venv/Scripts/python.exe -m mypy src
.venv/Scripts/python.exe -m pytest tests/test_hnsw.py -q      # 16 tests
.venv/Scripts/python.exe -m pytest tests -q                    # full suite, slower
```

Real build profile (one thread, real cached SciFact vectors). Use this, never
uniform random, for build numbers:

```bash
.venv/Scripts/python.exe scripts/profile_hnsw_build.py --real --threads 1
```

HNSW sweep (~12 minutes, run in the background). Writes
`results/scifact/hnsw_sweep.json`:

```bash
.venv/Scripts/python.exe scripts/run_sweep.py --dataset scifact --queries 60
```

Data paths: `cache/embeddings/bge-small-en-v1.5/scifact.corpus.npy`
(5183 x 384, float32), `results/scifact/*.json`.

---

## 2. What the project is

Retrieval stack over BEIR SciFact (5,183 docs) and a HotpotQA subset:
BM25, dense (bge-small), hybrid RRF, cross-encoder rerank, GraphRAG with
entities/communities/PPR, plus an extractive cited answer layer and a FastAPI
service. The owner also wrote their own HNSW twice: a Python core and a C++
core (`cpp/hnsw/`) that this handoff is about.

Status: v1.0 released. Milestones M1–M7 done. Remaining work is performance
parity with hnswlib, plus data/hardware-blocked evaluation items.

---

## 3. Finished work (do not redo)

### 3.1 Product milestones M1–M7 (done, committed, in `docs/PROGRESS.md`)

* M1 BM25 + dense on SciFact; FiQA BM25 only (FiQA dense blocked: 2.7 docs/s
  means ~6 h of CPU encoding; the gap is labelled in the README, not estimated).
* M2 hybrid RRF + cross-encoder. Rerank at depth 50 **lost** 0.8 nDCG@10; kept
  as a recorded negative result.
* M3 own HNSW, Python and C++ cores, compared against hnswlib and faiss-hnsw.
* M4 GraphRAG (entities, communities, multi-hop PPR).
* M5 FastAPI service, demo UI, write-up in `docs/WRITEUP.md`.
* M6 cited answer layer (`/answer`, `/communities`), extractive default,
  optional Ollama with marker validation, coverage + refusal logic.
* M7 answer-level eval on SciFact, 300 queries: 264 answered / 36 refused,
  citation precision 0.625, relevant doc in evidence 73 %, p95 163 ms.
  Faithfulness explicitly **not** measured and not claimed.

Current SciFact headline numbers (from `results/*.json`, 300 queries):

| Config | nDCG@10 | Recall@100 | p95 ms |
|---|---|---|---|
| bm25 | 0.6611 | 0.8852 | 3.9 |
| dense-bge-small-flat | 0.7127 | 0.9417 | 164 |
| dense-bge-small-hnswlib | 0.7127 | 0.9417 | 135 |
| dense-bge-small-own-hnsw-cpp | 0.7127 | 0.9417 | 124 |
| hybrid-rrf | 0.7009 | 0.9617 | 39 |
| hybrid-rrf-rerank | 0.6954 | 0.9463 | 11389 |
| graph-hybrid-ppr | 0.7028 | 0.9617 | 364 |

### 3.2 HNSW commit history (in order)

```
a71b220 perf(hnsw): profile the build and take it to 1.6x of hnswlib without losing recall  (T3b)
e18faa2 perf(hnsw): insert in level order to recover parallel build recall                    (T3)
513d207 bench(hnsw): profile the insert path and record the thread sweep
1bb1107 perf(hnsw): parallelise the C++ insert batch with per-node locks
```

**T3 (parallel build).** Profiling showed 76 % of the build inside distance
evaluations (105.6 M evals, 23.0 s of 30.4 s, synthetic corpus). Insert batches
now run on threads with per-node locks; vectors, levels and link arrays are
reserved before the workers start; `M=32`, `efConstruction=200`.
Real SciFact build fell 11.7 s → 2.1 s. Parallel build first lost recall
(1.0000 → 0.9850 at ef=80) because threads inserted high-level nodes before the
upper layers existed. Fix: sort each batch by level, highest first, ties keep row
order. Every node then links at all its levels. Recall back to 0.9650 / 1.0000 at
ef 10/80. Node ids stay `base + row`, so ids, level draws and Python parity are
unchanged. Parallel path is the default; `threads=1` still reproduces the old
graph exactly.

**T3b (closing the 2x gap).** Four changes:

1. Dot product: one AVX2 accumulator → **four** accumulators. One dependent FMA
   chain costs ~4 cycles per add, so the 384-dim dot was latency-bound.
2. Thread-local scratch: visited marks (per-node stamp + epoch), the two heaps,
   and the locked-path neighbour copy buffer are reused. A search walk allocates
   nothing; the final result vector is built on return. The node lock is held
   only long enough to copy the link list into the reused buffer.
3. Link lists stored **sorted**, holding the dot similarity next to the node id
   (12 bytes/link). A full list is re-pruned only when the new node beats the
   list's worst link. The forward link is written either way, so navigation is
   kept. This is the change that cut the evaluation count.
4. Lock stripes 64 → 512 (~10 nodes per lock on SciFact); the profile phase tag
   became thread-local (it was a shared int every worker wrote).

Numbers after T3b (`results/scifact/hnsw_profile_real.json`, one thread, real
vectors):

| | before | after |
|---|---|---|
| distance evaluations | 35.08 M (6769/vector) | 25.29 M (4879/vector) |
| time inside them | 7.33 s | 3.90–4.04 s |
| re-prune share | 4.55 s, 70 % | 2.02 s, 58 % |
| build, 1 thread, counters on | 11.40 s | 6.22 s |

Interleaved A/B on real vectors, 5 builds each, one process:

| Core | Build median | Recall ef=10 | Recall ef=80 |
|---|---|---|---|
| own-hnsw-cpp, all threads | 1.021 s | 0.9633–0.9683 | 0.9950–1.0000 |
| hnswlib | 0.654 s | 0.9183 | 0.9967 |

That is **1.56x hnswlib**, inside the 2x target (the sweep JSON records 1.117 s
vs 0.661 s = 1.69x; both are honest, they come from different runs — machine
state drifts on this box). Sequential build unchanged at 0.9650 / 1.0000 and the
same 267,905 links, so the graph is bit-identical to before the link-storage
change. Parallel build is not deterministic: 6 runs, median 0.9667 / 1.0000.

Thread sweep, synthetic corpus after T3b (`results/scifact/hnsw_profile_sweep.json`):

| Threads | Median s | Spread | Speedup | Recall |
|---|---|---|---|---|
| 1 | 11.40 | 0.44 | 1.0x | 1.000 |
| 2 | 4.13 | 0.11 | 2.76x | 0.998 |
| 4 | 2.74 | 0.12 | 4.16x | 0.998 |
| 8 | 1.91 | 0.07 | 5.98x | 1.000 |
| all (20) | 2.04 | 0.09 | 5.58x | 0.992 |

All-thread is **slower than 8 threads** on the synthetic corpus: random vectors
make every insert search further, so workers queue on the link locks. Peak RSS
58.5 MB, +13.5 MB over idle.

Search did not regress: isolated 60-query timing gives 106 µs/query at ef=10 for
the new core vs 177 µs for the old one (hnswlib 113–208 µs depending on run).
Sweep QPS columns are noisy on this machine; do not quote them for A/B.

### 3.3 Code review / cleanup pass (WRITTEN BUT NOT COMMITTED — see section 4)

`cpp/hnsw/hnsw_core.cpp`, `cpp/hnsw/hnsw_core.h`, `cpp/hnsw/profile_main.cpp`
were reviewed as a first reader would read them. Applied:

* `Link` renamed to `Sim` everywhere. The stored value is the **dot-product
  similarity** (larger = closer), not `1 - dot`; the old name was wrong and made
  the prune comparison look inverted. Header comment now says so.
* Prune-skip comment rewritten. It used to claim "as hnswlib does". It is
  **not** what hnswlib does (hnswlib always re-prunes when full). It is a
  deliberate divergence: the forward link keeps the graph navigable, and the
  skip cuts most distance evaluations. The comment now says that.
* Data-race note added: `search_layer_impl(locked=false)` reads link lists
  without a lock. Today it is only called from the single-threaded insert path.
  If `search()` were ever called during a parallel build, that read would race
  with another thread's lock-guarded `push_back`. Keep the unlocked path for the
  sequential case only.
* `search_layer_impl` comment corrected to "the search walk itself allocates
  nothing (the final result vector is built on return)".
* `.npy` reader in `profile_main.cpp` rejects `fortran_order`.
  `scripts/build_exe.py` added as a small CMake helper for the profile binary.
* Removed a duplicated tail block and a duplicate `prefetch_vector` at the end of
  `hnsw_core.cpp`. The file now ends with one `}  // namespace neuralsearch`.
* Docs updated with the T3b numbers: `docs/PROGRESS.md` (T3b section), `docs/DEVELOPMENT_ROADMAP.md` (item 1), `README.md`, `docs/WRITEUP.md`.

Verified after those edits: `build_cpp.py` exits 0, `ruff` clean, `mypy` clean
(37 files), `pytest tests/test_hnsw.py -q` 16 passed (including
`test_cpp_parallel_build_matches_sequential_recall`), profile still 6.218 s /
25.29 M evals / 4.04 s distance.

---

## 4. Exact current repository state — START HERE

`git status` right now:

```
 M cpp/hnsw/hnsw_core.cpp       (66 lines changed)
 M cpp/hnsw/hnsw_core.h         (23 lines changed)
 M cpp/hnsw/profile_main.cpp    (76 lines changed)
?? cpp/hnsw/avx2_check.cpp      temporary diagnostic, delete before committing
?? cpp/hnsw/bench_dot.cpp       temporary diagnostic, delete before committing
?? scripts/bench_dot.py         temporary diagnostic, delete before committing
?? scripts/build_exe.py         keep (useful CMake helper)
?? HANDOFF_FOR_KILO.md          this file, do not commit
```

So: **the section 3.3 cleanup is on disk, uncommitted, and untested since the
last verification round.** Step 1 below is to deal with it.

Note: `hnsw_core.cpp` / `.h` are LF in the working tree; git warns it will
convert to CRLF. Leave the line endings alone.

---

## 5. Remaining work, in order

### Step 1 — finish the cleanup commit (10 minutes)

1. Delete `cpp/hnsw/avx2_check.cpp`, `cpp/hnsw/bench_dot.cpp`,
   `scripts/bench_dot.py`. They were throwaway probes for "is the AVX2 path
   compiled in?"; the answer is yes (see 5.1). `avx2_check.cpp` even says
   "delete this file after the answer is in".
2. Re-run the gates: build_cpp.py, ruff, mypy, `pytest tests/test_hnsw.py -q`.
3. Commit only the three source files + `scripts/build_exe.py`, with the
   required footer:

```
perf(hnsw): name the link value for what it is and document the prune skip

<body: 1–2 sentences on why>

🤖 Generated with Codebuff
Co-Authored-By: Codebuff <noreply@codebuff.com>
```

4. Push to `main`. Do not force-push. One commit per tested unit.

### Step 2 — follow-up 1: attack the remaining distance cost

Where the 25.29 M evaluations go now (real vectors, one thread):
`search` 30 % / `prune` 58 % / `select` 11 % / `descent` 1 %.

The prune is still the target. Ideas, cheapest first:

* **Prune outside the node lock.** Collect the candidate list under the lock,
  release it, run the heuristic, re-take the lock and merge. Removes the long
  critical section that makes all-thread builds queue.
* **Bounded prune candidate list.** hnswlib prunes the union of existing links
  plus new links, capped at `M`. Check whether the current code re-prunes with a
  larger union than needed.
* **Layer-level lock** instead of per-node stripes, if step 4 goes the lock way.
* Re-measure with `profile_hnsw_build.py --real --threads 1` after each change.
  Success = fewer evaluations at the same 0.9650 / 1.0000 and the same 267,905
  links for `threads=1`.

Do **not** remove the prune skip. It is the reason the eval count fell, and it
is documented as a deliberate divergence.

### Step 3 — follow-up 2: cap the default thread count

Evidence today is synthetic-only (8 threads 1.91 s beats all-20 2.04 s) and that
corpus is not representative. The real-SciFact 8-vs-all measurement was started
but its result is not in this repo. Re-run it: build on real cached vectors at
1, 8 and 20 threads, 5 interleaved runs, record median + spread + recall, then:

* if 8 beats 20 on real vectors, cap the default at `min(8, hardware_concurrency)`
  in the Python binding, document the reason in `docs/PROGRESS.md`, and keep
  `--threads` able to override it;
* if 20 wins, leave the default alone and record the negative result.

Success: a default that is not the slowest setting on either corpus, with a
recorded number behind it.

### Step 4 — follow-up 3: stronger recall-parity guard

Today the only guard is `test_cpp_parallel_build_matches_sequential_recall` in
`tests/test_hnsw.py`: parallel vs sequential recall within a 0.05 tolerance.
That is loose and it does not catch a link-count or graph-shape regression.
Add, keeping the existing tolerance and the `threads=1` reproduces-the-old-graph
property:

* assert `threads=1` link count equals the known value (267,905 on the real
  corpus; use a fixture-sized corpus in the test, not the 12 MB `.npy`);
* assert parallel vs sequential **overlap** (share of identical neighbour ids),
  not only recall;
* assert `threads=1` is byte-identical across two builds (the sequential graph is
  deterministic — that property already holds and is worth locking down);
* keep the parity test, do not weaken it.

### Step 5 — follow-up 4: even out per-insert work

Parallel workers currently take work in level-descending order, so all the
expensive high-level inserts land at the front and the tail of the batch is
cheap. Options: interleave levels (highest, lowest, next-highest, ...), chunk by
estimated cost, or a cheap work-stealing counter. Success = lower spread across
thread counts and no recall change. Measure spread, not just median.

### Step 6+ — roadmap items, in the owner's order

From `docs/DEVELOPMENT_ROADMAP.md`:

2. **Answer faithfulness — blocked on data.** Need a small question/answer set
   with citations, or a model-judged protocol with a fixed judge. Do not claim
   improvement before it exists.
2b. **Coverage word forms — measured, not fixed.** "reduces" does not match
   "reduce"; 17 of 36 refusals would survive a 6-char prefix match. Work: light
   stemming in `content_terms`, re-run `benchmarks/analyse_answers.py` on a
   **split not used to pick the change**. Do not ship on the prefix upper bound.
3. **FiQA dense + hybrid — blocked on hardware.** Encode once on a GPU, cache
   `.npy`, re-run. 57,638 docs at 2.7 docs/s ≈ 6 h on CPU.
4. **Graph on FiQA — blocked on the extractor.** Blank spaCy pipeline gives noisy
   noun-phrase entities. Install `en_core_web_sm`, add an extractor preference to
   `BenchmarkRunner.graph`, compare on SciFact first.
5. **Query-type routing.** Graph helps multi-hop, costs 9x latency on single-hop.
   Small classifier over query features; evaluate on the two existing sets.
6. **SPLADE-style learned sparse as a fourth RRF member.** Beat 0.7127 nDCG@10 on
   SciFact or record a negative result.
7. **Incremental ingestion.** Content hashing per doc, append-only BM25 / vector
   store / graph updates plus a deletion path. Success: <1 % of entries change
   for one new doc and the ranking matches a full rebuild.

Housekeeping: keep `integrations/shopassist/` in sync when the answer layer
changes; re-run `benchmarks/report.py` after each benchmark so `TABLES.md`
matches the JSON.

---

## 6. Traps and conventions

* **Never quote sweep QPS across runs.** The machine drifts (the Python core fell
  1731 → 292 qps between two sweeps with no code change). Compare rows inside one
  run, or use isolated timing.
* **Build numbers only from real cached vectors** (`--real`), not uniform random.
  Random vectors make every insert search much further and distort thread counts.
* **`threads=1` must keep reproducing the old graph.** That property is used as
  the correctness anchor. Node ids are `base + row`; do not change the level draw
  order.
* **The prune skip is deliberate.** Comment it as a divergence from hnswlib,
  never as "as hnswlib does".
* **`search_layer_impl(locked=false)` is single-thread-only.** Do not call it from
  a parallel path without adding locking.
* **No ThreadSanitizer.** MSVC does not ship it. Locking is checked by parity and
  recall tests only. Say so; do not claim race-freedom.
* **Recall parity tolerance stays 0.05**; the measured gap is 0.003.
* Author is Rameshwor Poudel. Never commit secrets, datasets (`data/`, `cache/`,
  `*.npy`) or model weights. No force-push. One commit per tested unit, with the
  Codebuff footer shown in step 1.
* Numbers in `README.md`, `docs/WRITEUP.md`, `docs/PROGRESS.md` must match
  `results/*.json`. If you change a number, change all four places.
* Write prose in short, plain sentences, active voice, one idea per sentence.
