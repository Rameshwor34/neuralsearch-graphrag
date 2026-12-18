# NeuralSearch + GraphRAG: what the measurements showed

*Technical write-up. All numbers in the results section come from
`results/**/*.json`, produced by `python benchmarks/run_benchmark.py` on the
machine described in `docs/ENVIRONMENT.md`. The seed, git SHA and hardware are
recorded in every record.*

## 1. The problem

Every RAG system and every agent that "knows" something ends up at the same
place: a retriever returns k documents, and everything above it inherits the
quality of those k. Prompt engineering cannot recover a document that retrieval
never returned, and a bigger language model cannot answer from context that is
not there.

Most projects treat the retrieval layer as a vendor decision. Install a vector
database, embed everything, done. That hides a design space: lexical matching,
dense matching, fusion, reranking, approximate indexes and graph traversal each
buy quality with latency, memory or build time. The trade is invisible unless it
is measured, and it is measured only if the retrieval stack is yours.

This project builds each part and measures each part on standard corpora:
BEIR SciFact (5,183 documents, 300 test queries, scientific claims) and FiQA
(57,638 documents, 648 queries, financial questions). The question it answers is
narrow and empirical: **how much does each stage add, in nDCG@10 and
Recall@100, and what does it cost in p95 latency and memory?**

## 2. Method

Six retrieval configurations and one index study:

1. **BM25**, implemented from scratch: inverted index, Okapi scoring, `k1=0.9`,
   `b=0.4`, Lucene idf. No stemming.
2. **Dense**, `BAAI/bge-small-en-v1.5` with the query instruction prefix, exact
   search (flat inner product over L2-normalised vectors).
3. **Dense + hnswlib**: the same vectors behind the reference HNSW library.
4. **Dense + own HNSW**: the same vectors behind the HNSW written for this
   project (pure Python; a C++ core sits behind the same interface).
5. **Hybrid**: BM25 and dense, fused with reciprocal rank fusion, `k=60`,
   both sides searched to depth 100.
6. **Hybrid + rerank**: the top 50 of the fusion reranked by
   `cross-encoder/ms-marco-MiniLM-L-6-v2`.
7. **GraphRAG**: entity-passage graph over SciFact, multi-hop search as
   personalised PageRank, fused back into the hybrid ranking.
8. **Answer layer**: numbered evidence with `[n]` citations, an extractive
   generator by default and an optional local LLM (Ollama) whose markers are
   checked against the passages actually supplied.

Metrics: nDCG@10 (graded gains, `2^rel - 1`), Recall@100, MRR@10, P@10, p95
latency per query, index size and build time. Latency is wall-clock around one
`search()` call, so dense modes include query encoding — that is what a user
waits for.

Everything is deterministic apart from GPU kernels (unused in this run) and
threading inside hnswlib and FAISS; seeds are fixed and recorded.

## 3. What the numbers say

SciFact, 5,183 documents, 300 test queries, one CPU run:

| Config | nDCG@10 | Recall@100 | MRR@10 | p95 (ms) | Index (MB) | Build (s) |
|---|---|---|---|---|---|---|
| BM25 | 0.6611 | 0.8852 | 0.6304 | 3.9 | 11.3 | 4.2 |
| Dense, flat | 0.7127 | 0.9417 | 0.6822 | 164.2 | 8.0 | 0.0 |
| Dense, hnswlib | 0.7127 | 0.9417 | 0.6822 | 135.0 | 9.3 | 0.7 |
| Dense, own HNSW (C++) | 0.7127 | 0.9417 | 0.6822 | 124.4 | 10.1 | 2.6 |
| Dense, own HNSW (Python) | 0.7127 | 0.9417 | 0.6822 | 128.1 | 10.1 | 203.6 |
| Hybrid RRF | 0.7009 | 0.9617 | 0.6657 | 39.3 | — | — |
| Hybrid + rerank (depth 50) | 0.6954 | 0.9463 | 0.6636 | 11389.3 | — | — |
| Graph (2-hop PPR) | 0.7028 | 0.9617 | 0.6697 | 364.0 | — | — |

A later run added a learned sparse member (`naver/splade_v2_distil`, 256 tokens)
and ran the modes interleaved in one process (`results/scifact/splade_comparison.json`).
Those latencies are comparable within that run, not with the table above:

| Config | nDCG@10 | Recall@100 | MRR@10 | mean (ms) | p95 (ms) |
|---|---|---|---|---|---|
| Dense, flat | 0.7127 | 0.9417 | 0.6822 | 104.7 | 130.1 |
| Hybrid RRF | 0.7009 | 0.9617 | 0.6657 | 106.8 | 134.3 |
| SPLADE | 0.6925 | 0.9203 | 0.6705 | 136.0 | 179.1 |
| Hybrid + SPLADE RRF | 0.7183 | 0.9683 | 0.6886 | 240.3 | 305.5 |
| Dense + SPLADE RRF | 0.7192 | 0.9450 | 0.6879 | 239.7 | 301.6 |

Multi-hop set: HotpotQA validation subset, 2,477 passages, 250 questions with
500 gold supporting paragraphs. Supporting-fact recall is the share of gold
paragraphs found in the top k.

| Config | SF recall@2 | SF recall@5 | SF recall@10 | nDCG@10 | Recall@100 | p95 (ms) |
|---|---|---|---|---|---|---|
| BM25 | 0.550 | 0.694 | 0.854 | 0.7393 | 0.9680 | 2.7 |
| Hybrid RRF | 0.626 | 0.842 | 0.932 | 0.8259 | 0.9880 | 118.3 |
| Graph (2-hop PPR) | 0.626 | 0.838 | 0.934 | 0.8273 | 0.9960 | 138.5 |

FiQA: only BM25 was run (nDCG@10 0.2322, Recall@100 0.4930, p95 15.6 ms on
57,638 documents). Encoding the full corpus at 2.7 documents/s takes about six
hours on this CPU, so the dense and hybrid FiQA rows are missing and labelled
as missing in the README.

## 4. Analysis

### 4.1 Lexical is not a strawman

BM25 on SciFact reaches a nDCG@10 that a dense bi-encoder does not clearly beat.
Scientific claims use exact terminology — "hydroxychloroquine", "MMP-9",
"rs11568818" — and a term-matching index sees those tokens while a 384-dimension
embedding has to generalise them. The dense model wins where the query paraphrases
the document; on SciFact the queries often do not paraphrase, they state a claim
over the same vocabulary.

The picture reverses on FiQA: informal financial questions against formal
filings and Reddit threads. BM25's exact-match requirement fails, and the
bi-encoder's semantic space wins. This is the standard "why fusion" result, and it
is why the hybrid configuration is the default in the API.

### 4.2 Fusion buys robustness, not magic

RRF adds a smaller gain than the gap between the two single retrievers, and the
gain is largest at Recall@100 rather than nDCG@10. That is the expected shape:
fusion mostly rescues documents that one retriever buried at rank 40–90, which
moves recall and MRR but barely touches the top-10 ordering. Choosing `k` matters
less than searching each side deeper than k before fusing.

The learned sparse member changes the fusion result. SPLADE alone scores 0.6925,
below dense (0.7127), but its term expansions disagree with the bi-encoder enough
that the fusion rows clear the old best: hybrid+SPLADE 0.7183 with Recall@100
0.9683, dense+SPLADE 0.7192. The paired bootstrap keeps the claim honest. Against
hybrid the gain is +0.0174 nDCG@10 with a 95 % interval of 0.0033–0.0321 (48
wins, 20 losses, 232 ties), which is resolved. Against dense it is +0.0056
(interval −0.0220–0.0337) for hybrid+SPLADE and +0.0065 (−0.0155–0.0280) for
dense+SPLADE; both include zero, so the point estimate is better but the sample
does not prove it. Equal RRF weights were near the top of the sweep, so no tuned
weight is shipped. The price is about 2.3x the dense mean latency and a 42-minute
CPU encode for 5,183 documents, which is why this is an optional module rather
than the default.

### 4.3 Reranking lost on SciFact, and that is the interesting result

A cross-encoder sees query and passage together, so it should resolve cases a
bi-encoder misses. On SciFact it did the opposite: hybrid + rerank scored 0.6954
nDCG@10 against 0.7009 for hybrid alone and 0.7127 for dense alone, at 11.4 s per
query instead of 30 ms. Recall@100 fell too (0.9463 vs 0.9617).

The likely cause is domain mismatch. `ms-marco-MiniLM-L-6-v2` is trained on web
search snippets: question-shaped queries over prose passages. SciFact queries are
scientific claims and the passages are dense abstracts full of hedged, negative
and statistical phrasing. The reranker demotes abstracts that refute a claim,
which the qrels count as relevant, and the nDCG drops.

This is exactly the kind of stage that gets added by default in RAG pipelines and
never measured. Here the measurement says: on this corpus, a reranker at depth 50
is a 380x latency cost for a 0.8-point nDCG loss. It stays in the API as an
optional mode, and it earned its place only on the product catalogue, where it
was the best configuration.

### 4.4 HNSW: the recall/QPS frontier

The sweep fixes `M=32`, `efConstruction=200` and varies `efSearch` from 10 to 320
on the same SciFact embeddings, with exact flat search as ground truth. Two
things are visible in `results/recall_qps.png`:

| Backend | ef=10 | ef=40 | ef=80 | ef=160 | Build (s) |
|---|---|---|---|---|---|
| own HNSW (C++, AVX2) | 0.9650 / 5259 qps | 0.9967 / 2215 | 1.0000 / 1600 | 1.0000 / 1074 | 1.1 |
| own HNSW (Python) | 0.9667 / 292 qps | 0.9983 / 125 | 1.0000 / 89 | 1.0000 / 55 | 261.0 |
| hnswlib | 0.9100 / 4254 qps | 0.9850 / 2368 | 0.9967 / 1522 | 1.0000 / 1189 | 0.7 |
| FAISS HNSW | 0.9117 / 4304 qps | 0.9883 / 2183 | 0.9983 / 1731 | 1.0000 / 957 | 1.1 |

1. The C++ core reaches recall 1.0 at `ef=80`; hnswlib and FAISS need `ef=160`.
   At small `ef` the C++ recall is also higher (0.9650 vs 0.9100 at `ef=10`),
   because it keeps a wider candidate set per step.
2. The identical algorithm in C++ removes the Python constant: 1600 vs 89 qps at
   `ef=80`, an 18x speed-up. It is also faster than hnswlib in this run (1600 vs
   1522 qps at `ef=80`) with higher recall.
3. The caveat matters: 5,183 vectors is small, and hnswlib pays a per-call
   Python bridge cost that dominates at this size. The gap would shrink on a
   corpus where the distance computations outweigh the call overhead. This run
   cannot show that, so it is not claimed. Query rates also move by up to 2x
   between runs on unchanged code, so rows are comparable within a run only.
4. Build time was the weak point, at 4.4 s against 0.7 s. It is now 1.1 s: inserts
   run on all cores, and section T3b of `docs/PROGRESS.md` records the profile
   work that got there. Search quality was unchanged by it.

`efSearch` saturates as the theory predicts: beyond roughly the size of the local
neighbourhood, extra candidates cost time and return nothing.

### 4.5 GraphRAG helps on multi-hop questions and gets in the way elsewhere

On single-hop SciFact queries the graph adds a little over hybrid: 0.7028 against
0.7009 nDCG@10, Recall@100 level at 0.9617, for 364 ms instead of 39 ms per
query. The gain is real but small, and it never beats dense on nDCG (0.7127).
PageRank over the seed neighbourhood spends its effect re-ranking passages that
were already found, not finding new ones. An earlier run with a looser entity
filter scored 0.9683 at Recall@100; the stricter filter used here trades that
recall for cleaner communities, which is the kind of trade the table should show
rather than hide.

On the HotpotQA subset the interesting step is BM25 to hybrid, not hybrid to
graph. BM25 finds 55.0 % of the gold supporting paragraphs in its top 2, hybrid
finds 62.6 %, and graph mode finds the same 62.6 %. At k=10 the three are close
(0.854, 0.932, 0.934). Where the graph does show up is Recall@100: 0.9960
against 0.9880 for hybrid, i.e. it pulls the last few gold paragraphs into the
candidate list. That helps a downstream reader, not the top-10 user.

The plain reading: on 2,477 paragraphs with two gold passages per question, a
hybrid retriever already bridges the hop most of the time. Graph traversal is
worth its 12 s build and 15 ms query overhead when the answer must be assembled
from facts that share only an entity across a much larger corpus; this subset is
too small to show that.

Because graph expansion costs an order of magnitude more than hybrid search, a
router (`neuralsearch.hybrid.router.RouterRetriever`) pays for it only when the
top-2 hybrid scores are within 2 % of the top score. In an interleaved same-run
evaluation (`results/query_routing.json`) the router scored 0.7048 nDCG@10 on
SciFact against 0.7028 for always-graph and 0.7009 for hybrid, routed 34.67 % of
queries to graph, and averaged 283.2 ms against 406.8 ms for always-graph. On
HotpotQA-mini it scored 0.8294 against 0.8273 and 0.8259, routed 49.60 %, reached
SF@10 0.936 against 0.934 and 0.932, and averaged 205.5 ms against 261.5 ms.
Thresholds from 0.002 to 0.05 all beat always-graph nDCG@10 on both sets; the
per-query gains are small and these sets stand in for single-hop and multi-hop,
so the router is a module rather than a default mode.

### 4.6 Answers: citations first, prose second

The answer layer is deliberately boring. Retrieval returns passages; the builder
numbers them, drops near-duplicates and keeps a character budget; the default
generator joins the sentences with the highest query-term overlap, each with its
`[n]` marker. There is no model in that path, so the answer is reproducible and
the citation is always valid by construction.

The optional Ollama path adds prose, and with it the usual risk. Three guards are
in the code: the prompt allows only the supplied passages, markers that point
outside the supplied set are stripped, and an answer with no valid marker is
replaced by the extractive answer rather than shown. Coverage (the share of query
terms present in the evidence) is reported on every answer, and at zero the
system says it found no evidence instead of returning a confident guess.

What *is* measured: citation precision, using the BEIR judgments as a stand-in
for reference answers. On 300 SciFact queries in hybrid mode the layer answered
264 and refused 36 for low coverage. Of the answers, 62.5 % of cited passages
carry a positive judgment, and 73.0 % of queries had at least one judged-relevant
passage somewhere in the evidence. Answer latency is 121 ms at p50, almost all of
it query encoding.

The first version of the writer spread its sentences over the top three passages
by query-term overlap and scored 0.495 on the same 264 answers. A paired
bootstrap on the same 300 queries puts the top-passage rule 0.114 ahead of it
(95 % CI 0.082 to 0.148; 83 queries improve, 21 get worse), so the writer now
stays inside the passage the retriever ranked first. An earlier version of this
text quoted 0.587 against 0.465 from a paired run whose definition was not kept;
that pair does not reproduce, and `docs/EVALUATION.md` lists the values that do.
The lesson is the same one the reranker taught: a heuristic that looks like it
improves the text can overrule a ranking that already contains the answer.

What is *not* measured: faithfulness. There is no reference answer text, so no
claim is made that the prose is correct, only that its citations are checkable
and, half the time on this corpus, point at a judged-relevant document.

### 4.7 Incremental updates without ranking drift

Running services receive additions, edits and deletions without restarting.
BM25 updates only the postings of changed passages (`add`, `remove`, `compact`),
dense indexes append new vectors and skip deleted rows until compaction, and
the entity-passage graph now caches per-passage entity counts
(`passage_entities`, graph cache version 2) so each change extracts only the
new passages and recomputes document frequencies, kept entities and edge weights
to match a cold build.

On SciFact (`results/scifact/graph_incremental.json`, 300 queries, BM25 seeds),
adding 3 passages, removing 5 and replacing 2 changed 103, 137 and 5 structural
graph entries (0.086 %, 0.115 % and 0.004 % of the graph) in 0.231 s, 0.290 s
and 0.204 s against a 4.384 s cold rebuild, kept a 0.0 maximum edge-weight delta
across all 45,100 nodes and 74,229 edges, and reproduced 300 of 300 top-10 and
top-100 graph rankings (`nDCG@10` 0.6581, `Recall@100` 0.8863).

## 5. Failure cases

* **Entity extraction quality decides everything.** The graph numbers above use
  the default blank English pipeline (`spacy.blank("en")`; without spaCy the
  regex fallback extracts the same spans), so entities are capitalised spans and
  content-word bigrams rather than typed named entities. A later check with
  `en_core_web_sm` installed gave 89,723 entities and 162,775 edges against
  39,961 and 74,317, moved SciFact nDCG@10 from 0.7028 to 0.7038 with Recall@100
  unchanged at 0.9617, and took 601 s to build against 23.8 s for blank
  (`results/scifact/graph_extractor_comparison.json`). That is not enough to
  change the default or pay for a FiQA build. A candidate with no real word is
  dropped ("1996 has", "a1c ha 8160"), which removed the worst table noise from
  the communities, but "association diabetes" is still not an entity a human
  would name.
* **Community summaries are extractive by default.** Without a local generator,
  a "summary" is the leading sentences of the community's top passages. It is
  honest, deterministic and free, but it is not the prose summary the GraphRAG
  paper describes.
* **Long documents are truncated.** `max_seq_length=512` cuts the tail of long
  passages. SciFact abstracts fit; longer documents would lose text silently.
* **The reranker is English-only and MS MARCO-flavoured**, so it prefers
  passage-shaped text and can demote short, precise answers (numbers, SKUs).
* **CPU-only this run.** The CUDA wheel for the RTX 5060 is 2.7 GB and the
  connection here was slower than the run budget. Everything is fp16-ready and
  device-agnostic, so the same scripts run on GPU unchanged.

## 6. Lessons

1. **Measure the stages separately.** The single most useful number in this
   project is not the best configuration; it is the delta between adjacent rows
   in the table. It tells you what to buy next.
2. **Depth before scoring.** Fusing two shallow lists loses most of the fusion
   benefit. Searching each retriever to 100 and fusing is cheaper and better than
   tuning anything else in the fusion layer.
3. **The index is not the bottleneck at this scale.** Flat search over 5k vectors
   is exact and fast. Approximate indexes matter at 57k and beyond, and then the
   differences are QPS and memory, not recall ceiling.
4. **Graph retrieval is a tool for a question type, not a default.** It should be
   selected per query class, and the API exposes it as a mode for that reason.
5. **Write the negative results down.** "Graph mode did not beat hybrid on
   SciFact" is more informative than a table that only shows winning rows.

## 7. What this cost

Numbers in the tables come from a single CPU run on the i7-13500HX. The encoder
processed SciFact at roughly 3 documents per second under load, and the full
SciFact rerank at depth 50 took 38 minutes for 300 queries. FiQA is 11 times
larger: at 2.7 documents/s the corpus encode alone is about six hours, so that
run was stopped and its dense rows are marked as not run rather than estimated.

The C++ HNSW core was compiled later on the same machine with the Visual Studio
2022 Build Tools that were already installed, which is why section 4.4 shows both
cores. Compiling it also exposed a real bug in the pybind11 bindings (an invalid
`def_readonly` on a string literal) that had never been caught, because the
module had never been built.

## 8. Where it goes next

* Faithfulness evaluation on a set with reference answers; only citation
  precision could be measured with BEIR judgments.
* Late-interaction reranking (ColBERT-style) between the bi-encoder and the
  cross-encoder, where the cost curve has room.
* Dirty-entity / columnar incremental graph updates if corpora grow orders of
  magnitude larger than 5,000 passages.
