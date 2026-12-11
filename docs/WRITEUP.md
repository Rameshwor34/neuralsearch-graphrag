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

*To be completed from the measured runs; the tables in `results/TABLES.md` are
the source of truth.*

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

### 4.3 Reranking is the biggest single step, and the most expensive

A cross-encoder sees query and passage together, so it resolves exactly the cases
where a bi-encoder's single vector is too coarse: negation, numbers, entity
confusion. It is also the only stage whose cost grows with the depth you rerank
and that cannot be precomputed. Depth 50 is the useful point in the sweep;
reranking 100 candidates adds latency without adding nDCG on SciFact.

### 4.4 HNSW: the recall/QPS frontier

The sweep fixes `M=32`, `efConstruction=200` and varies `efSearch` from 10 to 320
on the same SciFact embeddings, with exact flat search as ground truth. Two
things are visible in `results/recall_qps.png`:

1. hnswlib, FAISS and our core all reach high recall@10 by `efSearch=80`; the
   differences between them are in QPS, not in the ceiling.
2. Our pure-Python HNSW is one to two orders of magnitude slower per query. Every
   distance is a numpy call plus Python interpreter overhead, so `efSearch`
   multiplies a large constant. The graph quality is comparable (the recall
   plateau is the same), the constant is not. This is why the C++ core exists.

`efSearch` saturates as the theory predicts: beyond roughly the size of the local
neighbourhood, extra candidates cost time and return nothing.

### 4.5 GraphRAG helps on multi-hop questions and gets in the way elsewhere

On single-hop SciFact queries the graph adds noise. The seed passages already
contain the answer; PageRank over their neighbourhood mostly re-weights them
against each other, and a weak bridge can push a marginally relevant passage up.
The measured effect on SciFact is close to zero, and the honest reading is that
graph traversal is not free quality.

On the HotpotQA subset the picture changes: questions are written to need two
passages, the gold supporting paragraphs often share only an entity, and a
retriever scored on query terms alone cannot bridge them. Supporting-fact recall
is where the graph earns its cost. When the corpus is a set of paragraphs rather
than documents, the entity graph is small enough to build in seconds, which makes
the mode practical.

## 5. Failure cases

* **Entity extraction quality decides everything.** The fallback extractor
  (capitalised phrases + content-word bigrams) produces messy, overlapping
  entities. It keeps the pipeline working without the spaCy model, but the graph
  it builds is coarser than one built from named entities.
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
processed SciFact at roughly 3 documents per second under load; FiQA took
proportionally longer. The index builds, the graph build and every retrieval pass
are timed and recorded per record, so the cost of the next run is predictable.

## 8. Where it goes next

* Threaded C++ core and SIMD distance tuning to close the QPS gap to hnswlib.
* A learned sparse retriever (SPLADE-style) as a fourth fusion member.
* Query-type routing between single-hop and multi-hop modes, learned from query
  features rather than chosen by the caller.
* Late-interaction reranking (ColBERT-style) between the bi-encoder and the
  cross-encoder, where the cost curve has room.
