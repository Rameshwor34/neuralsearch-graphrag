# Architecture

What the code does, module by module, and how the pieces connect. Numbers live in
the README and `docs/WRITEUP.md`; this file is about structure.

## Layers

```
data/ ──► lexical/ ─┐
    └──► dense/  ───┼──► hybrid/ ──► rerank/ ──► rag/ ──► api/
    └──► graph/  ───┘        │                     ▲
                             └─────────────────────┘  (graph mode feeds rag)
eval/  and  bench/  measure all of the above; benchmarks/ holds the entry points.
```

Each retriever implements one protocol (`neuralsearch.retrieval.Retriever`):

```python
class Retriever(Protocol):
    name: str
    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]: ...
    def stats(self) -> dict[str, Any]: ...
```

That is the whole coupling contract. The benchmark, the API, the answerer and the
tests all speak it, so a new mode is a new class, not a new code path.

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | project paths, seeding, git SHA, hardware info, JSON writing |
| `data/beir.py` | BEIR download (curl), checksum, cache, corpus/query/qrels parsing |
| `lexical/bm25.py` | own inverted index, Lucene idf, numpy postings |
| `lexical/retriever.py` | BM25 behind the `Retriever` protocol |
| `lexical/splade.py` | SPLADE-style learned sparse encoder, CSR corpus cache, sparse dot-product retriever |
| `dense/encoder.py` | sentence-transformers encoder, query prefix, fp16 when on GPU, vector cache |
| `dense/backends.py` | flat (numpy), FAISS flat/HNSW, hnswlib, own HNSW, one registry |
| `dense/colbert.py` | ColBERT-style token-level MaxSim retriever, token-embedding disk cache, incremental add/remove/compact |
| `dense/hyde.py` | HyDE wrapper: retrieve with a hypothetical answer embedding, fall back to the question |
| `dense/retriever.py` | encoder + index, query cache, per-query latency |
| `hnsw/python_hnsw.py` | pure-Python HNSW: level sampling, heuristic selection, search |
| `hnsw/selector.py` | picks the C++ extension when importable, else Python |
| `hybrid/rrf.py` | reciprocal rank fusion and weighted score fusion |
| `hybrid/retriever.py` | runs both sides to a depth, fuses, truncates |
| `hybrid/router.py` | seeds once; expands through the graph only when the top-2 hybrid scores are near-tied |
| `rerank/cross_encoder.py` | MiniLM cross-encoder wrapper, batched, device aware |
| `rerank/retriever.py` | reranks the top `depth` of a base ranking |
| `graph/entities.py` | spaCy NER / noun chunks / capitalised phrases, noise filter |
| `graph/build.py` | entity-passage bipartite graph, TF-IDF edge weights, incremental updates from cached per-passage entity counts, cache as checked gzipped JSON (no pickle) |
| `graph/communities.py` | Louvain on the entity projection, extractive or Ollama summaries |
| `graph/retriever.py` | seeds → k-hop neighbourhood → personalised PageRank → RRF |
| `rag/answer.py` | numbered evidence, dedupe, extractive answer, optional LLM, citations |
| `rag/conversation.py` | stateful conversation sessions with rolling context and idle expiry |
| `rag/decompose.py` | query decomposition with merged citation numbering, and an iterative retrieve/reason loop |
| `eval/metrics.py` | nDCG@10, Recall@100, MRR, P@10, latency percentiles |
| `eval/qa_dataset.py` | reference QA pairs built from BEIR queries and relevant passages |
| `eval/llm_judge.py` | LLM-judge correctness, grounding and refusal-appropriateness records |
| `client.py` | typed HTTP client for search, answers, streaming, conversations and documents |
| `experiment.py` | versioned experiment registry for result records |
| `retrieval.py` | the protocol, the evaluation harness, result records |
| `bench/pipeline.py` | one runner per dataset: builds every retriever, saves records |
| `api/service.py` | search, compare, explain, answer, communities, counters |
| `api/store.py` | `LiveIndex`, `DocumentStore`, append-only log, in-place BM25/dense/graph updates |
| `api/main.py` | FastAPI routes, validation, static UI |
| `api/bootstrap.py` | builds the service from cached data at first request |

## Data flow for one query

1. `POST /answer` validates the body (pydantic).
2. `SearchService.answer` selects the retriever for the mode.
3. The retriever returns `(doc_id, score)` pairs; dense modes encode the query
   first, which dominates latency on CPU.
4. `build_evidence` numbers the passages, drops near-duplicates and applies a
   character budget.
5. `evidence_coverage` measures how much of the query the evidence covers; below
   `min_coverage` the service refuses instead of answering.
6. The extractive generator (or the optional Ollama client) writes the answer with
   `[n]` markers that are validated against the supplied evidence.
7. The service records counters and returns JSON: answer, citations, evidence,
   coverage, latency, notes.

## Provenance and reproducibility

Every record in `results/` is written by `RunOutcome.record` and carries: config
name, dataset, split, top_k, metrics, latency stats, index stats, git SHA,
dirty flag, seed, UTC timestamp and hardware. `benchmarks/report.py` reads only
those files, so a table cannot drift from the measurement that produced it.

## Deliberate limits

* No GPU path is measured here; the code is device-agnostic and fp16-ready.
* FiQA dense is not run (CPU throughput), and the gap is labelled, not filled.
* The graph benchmark default extractor is `spacy.blank` (or the equivalent
  regex fallback), so "entities" are noun-phrase-like; `en_core_web_sm` is
  selectable but measured as +0.001 nDCG@10 for a 25x slower build on SciFact.
* SPLADE is an optional benchmark module with no API mode; its SciFact corpus
  encode takes 42 minutes on this CPU, and the fusion gain over dense is not
  statistically resolved at 95 %.
* Answer quality is not benchmarked; only citation validity and refusal are tested.
