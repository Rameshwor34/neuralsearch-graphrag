# Development roadmap

What is left, in the order I would do it, with the reason and the measurement
that would settle each item. Done items are in `docs/PROGRESS.md`.

## 1. Parallel C++ HNSW build — done, 1.6x hnswlib

Profiling found 76 % of the build in distance evaluations. Insert batches now
use per-node locks, with vectors, levels and link arrays reserved up front.
Build on real SciFact vectors fell from 11.7 s to 2.1 s. Section T3 in
`docs/PROGRESS.md` has those numbers.

The parallel build first lost 1.5 points of recall at high `ef` (1.0000 to
0.9850), because threads inserted high-level nodes before the upper layers
existed, so those nodes never linked there. Inserting the batch in descending
level order fixed it. The parallel path stays the default.

T3b then took the build to 1.02 s against 0.65 s for hnswlib, 1.56x and inside
the 2x target, at unchanged recall. The wins were a 4-accumulator dot product,
thread-local search scratch, sorted link lists with their distances stored (so
a full list is only pruned when the new node beats its farthest link), and 512
lock stripes instead of 64.

Work left, if this is picked up again: the T3b synthetic sweep had all 20
threads slower than 8 because every insert searched further and workers queued
on the link locks. On the real SciFact vectors 20 threads win, 0.127 s against
0.173 s for 8 (`hnsw_profile_real_threads.json`), so the default stays at the
hardware concurrency. Re-pruning outside the node lock is done and made the
parallel build about 4 % faster with one thread unchanged (see "Pruning outside
the node lock" in `docs/PROGRESS.md`). A clean synthetic rerun on an idle
machine would show whether the interleave and that change also removed the
synthetic slowdown; attempts on 2026-12-15 ran under heavy machine load and
were discarded. Success stays: within 2x of hnswlib at unchanged recall,
verified by `python scripts/run_sweep.py`.

## 2. Answer faithfulness — harness built, measurement pending

Citation precision is measured (0.625 on SciFact, 95 % CI 0.566–0.684).
Faithfulness is not, because there is no fixed reference answer set. The
harness now exists: `eval/qa_dataset.py` builds reference answer spans from
BEIR queries and relevant documents, and `eval/llm_judge.py` records
correctness, citation grounding and refusal appropriateness from an LLM judge.
The spans are extracted from corpus passages rather than written by annotators,
and no fixed-judge run has been committed yet. Work: run the judge with a fixed
model and dataset, write the record under `results/`, and report answer
accuracy next to citation precision. Do not claim improvement before this
exists. Definitions and the refusal analysis are in `docs/EVALUATION.md`.

## 2b. Coverage word forms — measured, stemming not shipped

Coverage compares whole words, so "reduces" does not match "reduce".
`benchmarks/evaluate_stemming.py` tested the Snowball English stemmer on the
existing dev/test split (`results/scifact/coverage_stemming.json`). Stemming
would answer 16 of 36 refusals, but those newly answered queries average 0.3125
citation precision and answered precision falls from 0.625 to 0.606 (test half
0.6316 to 0.6286). That misses the success rule ("fewer refusals without a fall
in citation precision"), so the whole-word matcher and 0.5 threshold stay as
they are. Details are in `docs/EVALUATION.md` section 8. Revisit only with a
better term matcher or answer writer, and validate on a fresh held-out split.

## 3. FiQA dense and hybrid — blocked on hardware

57,638 documents at ~2.7 docs/s on this CPU is about six hours. Work: encode once
on a GPU, cache the `.npy`, then run the same script. The FiQA BM25 row is already
measured; the table shows the gap instead of an estimate.

## 4. Graph on FiQA — measured, not worth building

`en_core_web_sm` is installed and the extractor is selectable
(`BenchmarkRunner.graph(extractor=...)`, `--graph-extractor` on the CLI; the
default is `blank` so recorded results do not depend on the model). On SciFact
(`results/scifact/graph_extractor_comparison.json`) the blank and regex paths
produce the same graph (39,961 entities, 74,317 edges, 0.7028 nDCG@10). The
spaCy model extracts 89,723 entities and 162,775 edges, takes 601 s to build
instead of 23.8 s (regex 4.9 s), and moves nDCG@10 to 0.7038 with Recall@100
unchanged at 0.9617. At that throughput a 57,638-passage FiQA graph would take
about 1.9 hours for a +0.001 nDCG move on the only measured corpus, so it is not
built. Revisit only with a faster or visibly better extractor.

## 5. Query-type routing — done, relative-margin router

`RouterRetriever` (`neuralsearch.hybrid.router`) searches hybrid once and expands
through the graph only when the top-2 hybrid scores are within 2 % of the top
score. On the two proxy sets (`results/query_routing.json`) it beats both
hybrid and always-graph nDCG@10 at lower mean latency than graph: SciFact 0.7048
against 0.7009 / 0.7028, routing 34.67 % of queries (283.2 ms vs 406.8 ms);
HotpotQA-mini 0.8294 against 0.8259 / 0.8273, routing 49.60 % (205.5 ms vs
261.5 ms). Thresholds from 0.002 to 0.05 all beat always-graph on both sets.
Question-word, token and entity-count features had near-zero correlation with
the graph delta, so the shipped policy uses only the retrieval margin. The gains
are small and the proxy sets cover only two corpora; the router is a module, not
a default API mode.

## 6. Learned sparse retrieval (SPLADE-style) — done, fusion clears the point estimate

`neuralsearch.lexical.splade` implements the masked-LM sparse encoder, a CSR
corpus cache keyed by model and max-length, and sparse dot-product retrieval;
`benchmarks/evaluate_splade.py` evaluates it alone and in RRF
(`results/scifact/splade_comparison.json`). With `naver/splade_v2_distil` at 256
tokens on SciFact, SPLADE alone scores 0.6925 nDCG@10, below dense (0.7127).
Hybrid+SPLADE scores 0.7183 with Recall@100 0.9683 and dense+SPLADE 0.7192, both
above the old best in point estimate. The paired bootstrap is more cautious:
hybrid+SPLADE beats hybrid by +0.0174 (95 % CI 0.0033–0.0321) but beats dense by
only +0.0056 (CI −0.0220–0.0337), and dense+SPLADE by +0.0065 (CI
−0.0155–0.0280), so the dense comparison is not resolved on this sample. Equal
weights were near the best in the sweep and are what ships. The cost is a 2525 s
CPU encode (2,016,960 nonzeros, 16.2 MB) and about 2.3x the dense mean latency;
it stays an optional module, not an API default. Revisit with the full
cocondenser model on a GPU or a fresh query set.

## 7. Incremental ingestion

Done: `POST /documents` and `DELETE /documents/{id}` change a running service.
New passages are encoded once and appended to the vector index (flat, FAISS,
hnswlib and our HNSW all grow in place); deletions are skipped at once and
compacted away past a fifth of the index; the entity graph gains and loses
passages in place; an append-only log with saved vectors replays on restart.

BM25 now changes in place too. An add appends to the postings of the new
passage's words, a removal takes the passage out of the postings of its own
words, and IDF is worked out at query time from each term's document count, so
nothing else is touched. Removed passages leave an empty slot until a quarter
of the slots are empty, then a compaction renumbers the rest in order. Scores
equal a fresh build after any series of changes (`tests/test_bm25_incremental.py`
checks this over random changes in both IDF modes), and ties go to the passage
indexed first, so the ranking matches too. On a synthetic 50,000-document
corpus one add takes 2.2 ms and one removal 6.1 ms; a rebuild takes 5.2 s.

Done: the graph's edge weights are now recomputed from cached per-passage
entity counts on every add, remove or replace, so the graph ranks a fixed query
set the same as a full rebuild (`benchmarks/evaluate_graph_incremental.py`,
`results/scifact/graph_incremental.json`). On SciFact, after adding 3 passages
(103 structural entries changed, 0.0862 %), removing 5 (137 entries, 0.1147 %)
and replacing 2 (5 entries, 0.0042 %) for 5,178 live passages (blank extractor,
BM25 seeds), all 45,100 nodes, 74,229 edges and weights match a cold rebuild
with a maximum weight delta of 0.0, the dropped-entity set is identical, and all
300 graph rankings match at top-10 and top-100 (nDCG@10 0.6581, Recall@100
0.8863, delta 0.0). An add takes 0.231 s for 3 passages, a remove 0.290 s for 5,
and a single-pass replace (`update_passages`) 0.204 s for 2, against a 4.384 s
cold rebuild. The cache stores 74,229 per-passage entity counts across 5,178
passages and moved to format version 2; version 1 caches are refused and rebuilt
once. Tests in `tests/test_graph_incremental.py` and `tests/test_documents.py`
cover random add/remove/replace sequences, entities dropping out and reviving as
the document-frequency cap changes, isolated passages, `LiveIndex` batch
updates, and cache/log replay round trips.

Work left: the per-change recompute walks all cached passages, which is cheap
at 5k passages and measured above; a corpus orders of magnitude larger would
need dirty-entity updates or a columnar count cache. Title-link graphs are built
offline for the multi-hop benchmark and are not updated incrementally through
the documents API.

## Housekeeping

* `integrations/shopassist/` keeps its own evaluation; keep it in sync when the
  answer layer changes, and re-run it before quoting the Chroma comparison.
* Re-run `benchmarks/report.py` after every benchmark run so `TABLES.md` matches
  the JSON files.
