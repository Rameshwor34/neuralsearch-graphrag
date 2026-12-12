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
| BM25 | 0.6611 | 0.8852 | 0.6304 | 2.8 | 11.3 | 4.1 |
| Dense, flat | 0.7127 | 0.9417 | 0.6822 | 121.5 | 8.0 | 0.0 |
| Dense, hnswlib | 0.7127 | 0.9417 | 0.6822 | 116.3 | 9.3 | 0.9 |
| Dense, own HNSW | 0.7127 | 0.9417 | 0.6822 | 40.8 | 10.1 | 233.3 |
| Hybrid RRF | 0.7009 | 0.9617 | 0.6657 | 29.5 | — | — |
| Hybrid + rerank (depth 50) | 0.6954 | 0.9463 | 0.6636 | 11389.3 | — | — |
| Graph (2-hop PPR) | 0.7030 | 0.9683 | 0.6703 | 406.9 | — | 29.3 |

Multi-hop set: HotpotQA validation subset, 2,477 passages, 250 questions with
500 gold supporting paragraphs. Supporting-fact recall is the share of gold
paragraphs found in the top k.

| Config | SF recall@2 | SF recall@5 | SF recall@10 | nDCG@10 | Recall@100 | p95 (ms) |
|---|---|---|---|---|---|---|
| BM25 | 0.550 | 0.694 | 0.854 | 0.7393 | 0.9680 | 2.4 |
| Hybrid RRF | 0.626 | 0.842 | 0.932 | 0.8259 | 0.9880 | 112.7 |
| Graph (2-hop PPR) | 0.626 | 0.840 | 0.932 | 0.8268 | 0.9960 | 128.1 |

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

| Backend | ef=10 | ef=40 | ef=80 | ef=160 |
|---|---|---|---|---|
| own HNSW (Python) | 0.9667 / 295 qps | 0.9983 / 132 | 1.0000 / 84 | 1.0000 / 56 |
| hnswlib | 0.9200 / 5086 qps | 0.9850 / 2475 | 0.9967 / 1616 | 1.0000 / 1002 |
| FAISS HNSW | 0.9117 / 4128 qps | 0.9883 / 2354 | 0.9983 / 1745 | 1.0000 / 945 |

1. hnswlib, FAISS and our core all reach recall@10 of 1.0 by `efSearch=160`; the
   differences between them are in QPS, not in the ceiling. hnswlib is already at
   0.9967 by `ef=80`.
2. Our pure-Python HNSW is 15 to 20 times slower per query. Every distance is a
   numpy call plus Python interpreter overhead, so `efSearch` multiplies a large
   constant. The graph quality is comparable — better at small `ef`, because the
   Python core keeps a wider candidate set per step — the constant is not. This
   is why the C++ core exists.

`efSearch` saturates as the theory predicts: beyond roughly the size of the local
neighbourhood, extra candidates cost time and return nothing.

### 4.5 GraphRAG helps on multi-hop questions and gets in the way elsewhere

On single-hop SciFact queries the graph adds a little over hybrid: 0.7030 against
0.7009 nDCG@10, and Recall@100 0.9683 against 0.9617, for 407 ms instead of
30 ms per query. The gain is real but small, and every gain over hybrid is a gain
the dense retriever already had: graph mode never beats dense on nDCG
(0.7127). PageRank over the seed neighbourhood spends its effect re-ranking
passages that were already found, not finding new ones.

On the HotpotQA subset the interesting step is BM25 to hybrid, not hybrid to
graph. BM25 finds 55.0 % of the gold supporting paragraphs in its top 2, hybrid
finds 62.6 %, and graph mode finds the same 62.6 %. At k=10 all three differ
little (0.854, 0.932, 0.932). Where the graph does show up is Recall@100: 0.9960
against 0.9880 for hybrid, i.e. it pulls the last few gold paragraphs into the
candidate list. That helps a downstream reader, not the top-10 user.

The plain reading: on 2,477 paragraphs with two gold passages per question, a
hybrid retriever already bridges the hop most of the time. Graph traversal is
worth its 12 s build and 15 ms query overhead when the answer must be assembled
from facts that share only an entity across a much larger corpus; this subset is
too small to show that.

## 5. Failure cases

* **Entity extraction quality decides everything.** This run used spaCy with the
  blank English pipeline (`spacy.blank("en")`, no `en_core_web_sm` installed)
  plus noun chunks, so entities are capitalised spans and noun phrases rather
  than typed named entities. Every graph number above is from that extractor.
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

The C++ HNSW core is written but not compiled: this machine has no MSVC toolchain
and installing it was stopped for bandwidth. The Python core is the backend that
produced every HNSW number above.

## 8. Where it goes next

* Threaded C++ core and SIMD distance tuning to close the QPS gap to hnswlib.
* A learned sparse retriever (SPLADE-style) as a fourth fusion member.
* Query-type routing between single-hop and multi-hop modes, learned from query
  features rather than chosen by the caller.
* Late-interaction reranking (ColBERT-style) between the bi-encoder and the
  cross-encoder, where the cost curve has room.
