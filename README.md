# NeuralSearch + GraphRAG

[![CI](https://github.com/Rameshwor34/neuralsearch-graphrag/actions/workflows/ci.yml/badge.svg)](https://github.com/Rameshwor34/neuralsearch-graphrag/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![C++](https://img.shields.io/badge/C%2B%2B-17%20%2B%20pybind11-00599C)](cpp/hnsw)

Retrieval quality caps every RAG and agent system. Most projects treat the vector
database as a black box, then tune prompts to work around bad retrieval. This
project builds the whole retrieval stack from parts — own BM25, own HNSW in Python
and C++ (with a parallel build), dense encoders, an optional SPLADE learned-sparse
encoder, reciprocal-rank fusion, a cross-encoder reranker, a GraphRAG layer, a
margin-based query router and a cited-answer layer — and measures every
configuration instead of guessing.

## Why

A vector index is one point in a design space. Lexical matching wins on rare
terms and exact identifiers; dense matching wins on paraphrase; fusion wins where
either alone is brittle; a cross-encoder wins on the top-10; a graph wins when
the answer needs two passages that share no words. Each step costs something in
latency, memory or build time. The only way to choose is to measure on a fixed
corpus with fixed queries and fixed seeds.

## Architecture

```mermaid
flowchart LR
    Q[Query] --> B[BM25<br/>own inverted index]
    Q --> E[Encoder<br/>bge-small / e5-small]
    Q -.-> P[SPLADE<br/>optional, CSR sparse]
    E --> D[Dense index<br/>FAISS flat · hnswlib · own HNSW]
    B --> R[RRF fusion]
    D --> R
    P -.-> R
    R --> C[Cross-encoder rerank<br/>MiniLM MS MARCO]
    R --> G[GraphRAG<br/>entity graph + PageRank]
    R -.-> RT[Router<br/>graph only when top-2 margin < 2 %]
    RT -.-> G
    C --> A[Answerer<br/>evidence + [n] citations]
    G --> A
    A --> S[FastAPI<br/>/search /answer /explain /metrics]
    S --> U[Demo UI]
```

Dashed edges are optional modules (`neuralsearch.lexical.splade`,
`neuralsearch.hybrid.router`): they are measured in the benchmarks below but are
not API modes, because their gains are small or their cost is high.

Data path: BEIR archive → cached corpus → BM25 postings and normalised
embeddings (cached `.npy`) → indexes → retrievers → metrics, all recorded in
`results/*.json` with git SHA, seed and hardware.

## Demo UI (checked in a real browser)

![Answer with citations](docs/screenshots/ui-answer.png)

One query returns a cited answer, every mode side by side, the graph explanation
behind the top hit and the entity communities. Each `[n]` marker in the answer is
a link to the evidence card it came from; clicking it scrolls to that card and
highlights it as used.

![Entity communities](docs/screenshots/ui-communities.png)

Screenshots are captured from the running service with
`python scripts/capture_ui.py --base-url http://127.0.0.1:8000/`. The interaction
checks are automated in `tests/test_ui_smoke.py`: Playwright drives Chromium
against an in-process stub server (no model, no data, no network) and covers the
normal answer, the citation jump, the refusal badge, an empty query, an over-long
query and the communities panel:

```bash
python -m pip install playwright && python -m playwright install chromium
python -m pytest tests/test_ui_smoke.py
```

What the browser run found and what was fixed: form validation errors used to be
dumped into the status line as raw JSON (now a sentence such as `query: String
should have at least 1 character`), a failed query used to leave the previous
answer on screen (now hidden), and the health chip stayed on "cold start" until a
page reload (now refreshed after every successful query). One limitation stays:
the demo's own example query, *does aspirin reduce the risk of heart attack*, is
refused at 40 % coverage although the corpus has on-topic passages — the corpus
says "reduces" and the query says "reduce", and coverage compares literal word
forms. It is measured, not hidden: see `docs/WRITEUP.md` §5.

## Stack

| Layer | Choice |
|---|---|
| Lexical | Own Okapi BM25, inverted index with numpy postings |
| Learned sparse | Optional SPLADE (`naver/splade_v2_distil`), CSR sparse dot product |
| Dense | `sentence-transformers` (bge-small-en-v1.5, e5-small-v2), fp16 on GPU |
| ANN | FAISS (flat, HNSW), hnswlib, and own HNSW (Python + C++/pybind11, multi-threaded build) |
| Fusion | Reciprocal rank fusion, weighted score fusion |
| Routing | `RouterRetriever`: graph expansion only when the top-2 hybrid margin is under 2 % |
| Rerank | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Graph | spaCy entities, networkx bipartite graph, Louvain communities, personalised PageRank |
| Answer | Evidence builder with `[n]` citations; extractive from the top-ranked passage by default, optional local Ollama prose |
| Service | FastAPI, Docker, Prometheus-style `/metrics` |
| Eval | Own nDCG@10, Recall@100, MRR, p95 latency, index size, build time; citation precision and paired bootstrap CIs for answers |

## Math

* **BM25** — probabilistic relevance model, term-frequency saturation via
  `k1`, length normalisation via `b`, Lucene idf form. Derivation:
  [`docs/math/bm25.md`](docs/math/bm25.md).
* **RRF** — `sum w_r / (k + rank_r(d))`; scale-free fusion with a `k` that
  damps the head. Notes: [`docs/math/rrf.md`](docs/math/rrf.md).
* **HNSW** — geometric level sampling `floor(-ln U / ln M)`, heuristic neighbour
  selection, `efSearch` as the recall/latency dial. Notes:
  [`docs/math/hnsw.md`](docs/math/hnsw.md).
* **GraphRAG** — entity-passage bipartite graph with TF-IDF edge weights,
  multi-hop search as personalised PageRank over the seed neighbourhood. Notes:
  [`docs/math/graphrag.md`](docs/math/graphrag.md).

## Milestones

- [x] **M1** BM25 (own) + dense baselines on BEIR SciFact and FiQA — SciFact
      complete; FiQA BM25 only (dense blocked by CPU throughput, see below)
- [x] **M2** Hybrid RRF + cross-encoder rerank, ablation table — measured, and
      the reranker loses nDCG on SciFact: reported as a negative result
- [x] **M3** Own HNSW (Python, then C++) vs hnswlib: recall@10 vs QPS — both
      cores measured; the C++ core is faster than hnswlib at equal recall
- [x] **M4** GraphRAG: entities, communities, multi-hop on HotpotQA subset
- [x] **M5** FastAPI service, demo UI, write-up
- [x] **M6** Cited-answer layer (`/answer`, `/communities`) with coverage-based
      refusal and citation validation
- [x] **M7** Answer-level evaluation: citation precision 0.625 on 300 SciFact
      queries; faithfulness not measured (no reference answers)

Work after v1.0 (2026-12-13 to 2026-12-15), each measured before it was kept:

- [x] Parallel C++ HNSW build: 11.7 s on one thread → 1.02 s on SciFact vectors
      (hnswlib 0.65 s, so 1.56x), recall kept by inserting each batch in
      descending level order
- [x] Entity extractor selection (`--graph-extractor`): `en_core_web_sm` measured
      against the blank extractor; the blank one stays the default
- [x] Snowball stemming for answer coverage: measured, **not shipped** (it lowers
      citation precision)
- [x] Query-type routing by the top-2 hybrid margin
- [x] SPLADE learned sparse retrieval as an RRF fusion member

## Results

Numbers below are generated by `python benchmarks/run_benchmark.py --all` and
summarised in [`results/TABLES.md`](results/TABLES.md), except the SPLADE,
routing and answer tables, which come from `benchmarks/evaluate_splade.py`,
`benchmarks/evaluate_routing.py` and `benchmarks/evaluate_answers.py`. Every cell
comes from a `results/**/*.json` file that records the command, seed, git SHA and
hardware.

### SciFact (5,183 documents, 300 test queries, CPU run)

| Config | nDCG@10 | Recall@100 | MRR@10 | p95 (ms) | Index (MB) |
|---|---|---|---|---|---|
| bm25 | **0.6611** | 0.8852 | 0.6304 | 3.9 | 11.3 |
| dense-bge-small-flat | **0.7127** | 0.9417 | 0.6822 | 164.2 | 8.0 |
| dense-bge-small-hnswlib | 0.7127 | 0.9417 | 0.6822 | 135.0 | 9.3 |
| dense-bge-small-own-hnsw (C++) | 0.7127 | 0.9417 | 0.6822 | 124.4 | 10.1 |
| dense-bge-small-own-hnsw (Python) | 0.7127 | 0.9417 | 0.6822 | 128.1 | 10.1 |
| hybrid-rrf | 0.7009 | 0.9617 | 0.6657 | 39.3 | — |
| hybrid-rrf-rerank † | 0.6954 | 0.9463 | 0.6636 | 11389.3 | — |
| graph-hybrid-ppr | 0.7028 | 0.9617 | 0.6697 | 364.0 | — |

† The rerank row is from the 2026-12-11 run: at 11 s per query it needs its own
session. Every other row was measured in one run on 2026-12-12 with the C++ core
built. p95 in the dense rows is dominated by query encoding (about 120 ms) rather
than by the index, so the honest index comparison is the sweep table below, which
runs all four backends in one process on the same vectors.

Three findings worth stating plainly, because two of them are negative:

* Dense beats BM25 by 5 points of nDCG@10 here, and every ANN backend matches
  exact search on nDCG@10 and Recall@100 at `efSearch=64`.
* **The cross-encoder made SciFact worse** (0.6954 vs 0.7009 hybrid, 0.7127 dense).
  MiniLM trained on MS MARCO prefers web-style passages; on biomedical claim
  verification it demotes correct abstracts. It also costs 11.4 s per query on
  this CPU at depth 50.
* The graph helps nDCG slightly over hybrid (0.7028 vs 0.7009) at 9x the latency,
  and ties hybrid on Recall@100 (0.9617) after the entity filter described in
  `docs/WRITEUP.md`. On SciFact the graph no longer beats the Recall@100 of the
  earlier run; the difference is the stricter entity filter. The default blank
  extractor stays: `en_core_web_sm` adds 0.001 nDCG@10 (0.7038) with the same
  Recall@100 and is 25x slower to build (`results/scifact/graph_extractor_comparison.json`).

### Learned sparse fusion (2026-12-15)

`neuralsearch.lexical.splade` encodes text into a sparse vocabulary vector
(`log1p(relu(logits))` max-pooled over tokens) and searches a CSR document matrix.
A later interleaved run on the same 300 SciFact queries added it as an RRF member
(`results/scifact/splade_comparison.json`; `naver/splade_v2_distil`, 256 tokens,
CPU):

| Config | nDCG@10 | Recall@100 | MRR@10 | mean (ms) | p95 (ms) |
|---|---|---|---|---|---|
| dense-flat | 0.7127 | 0.9417 | 0.6822 | 104.7 | 130.1 |
| hybrid-rrf | 0.7009 | 0.9617 | 0.6657 | 106.8 | 134.3 |
| splade | 0.6925 | 0.9203 | 0.6705 | 136.0 | 179.1 |
| hybrid-splade-rrf | 0.7183 | **0.9683** | **0.6886** | 240.3 | 305.5 |
| dense-splade-rrf | **0.7192** | 0.9450 | 0.6879 | 239.7 | 301.6 |

SPLADE alone trails dense, but it is complementary: both fusion rows beat the
previous best 0.7127 in point estimate. The paired bootstrap is honest about the
size: hybrid+SPLADE gains +0.0174 nDCG@10 over hybrid (95 % CI 0.0033–0.0321,
48 wins / 20 losses / 232 ties), but only +0.0056 over dense (CI −0.0220–0.0337)
and dense+SPLADE +0.0065 over dense (CI −0.0155–0.0280); the dense comparisons
include zero. Equal weights are near the top of the sweep, so no tuned weight is
shipped. The cost is real: 42 minutes to encode 5,183 documents on this CPU
(2,016,960 nonzeros, 16.2 MB) and about 2.3x the dense mean latency. The mode is
an optional module, not an API default:

```bash
python -m pip install -e ".[splade]"
python benchmarks/evaluate_splade.py --datasets scifact \
  --splade-model naver/splade_v2_distil --max-length 256 --threads 20
```

### FiQA (57,638 documents, 648 test queries)

| Config | nDCG@10 | Recall@100 | MRR@10 | p95 (ms) | Index (MB) |
|---|---|---|---|---|---|
| bm25 | 0.2322 | 0.4930 | 0.2872 | 15.6 | 82.9 |
| dense-bge-small-* | not run | — | — | — | — |
| hybrid-rrf | not run | — | — | — | — |

The FiQA dense rows are missing, not hidden: encoding 57,638 documents ran at
2.7 documents/s on this CPU (about 6 hours), so the run was stopped. The BM25
row is real and matches the published BEIR baseline (~0.236 nDCG@10). The script
is the same one that produced SciFact; on a GPU it is a few minutes:

```bash
python benchmarks/run_benchmark.py --datasets fiqa --modes bm25,dense,hybrid
```

### ShopAssist AI: replacing ChromaDB

`integrations/shopassist/` holds a Chroma-shaped adapter (`query(query_texts,
`n_results, where)`) and the before/after measurement. The catalogue here is a
generated 240-product sample: ShopAssist's Chroma store is not on this machine,
and the queries are derived from the products the way a shopper would phrase
them. `chromadb` is not installed, so the baseline is the documented equivalent
of Chroma's default: `all-MiniLM-L6-v2` + HNSW cosine at the default `ef`.

| Config | nDCG@10 | MRR@10 | p95 (ms) |
|---|---|---|---|
| chroma-default-equivalent | 0.3743 | 0.5554 | 389 |
| neuralsearch-bm25 | 0.4039 | 0.6654 | 3.4 |
| neuralsearch-dense | 0.3875 | 0.5713 | 653 |
| neuralsearch-hybrid | 0.3878 | 0.5829 | 750 |
| neuralsearch-hybrid-rerank | **0.4061** | 0.5989 | 2367 |

The honest reading: the best replacement gains **+0.032 nDCG@10 (+8.5 %
relative) and +0.04 MRR over the Chroma default**, and plain BM25 already gets
0.4039 at 3.4 ms. On a small, keyword-heavy catalogue the lexical index is hard
to beat, and the dense and hybrid modes are slower on CPU because query encoding
dominates. The rerank mode is the best quality and the worst latency (2.4 s).

### Multi-hop: HotpotQA subset (2,477 passages, 250 questions, 500 gold paragraphs)

Supporting-fact recall (SF) is the share of gold paragraphs in the top k — the
question is not "is the answer ranked first" but "did we find both facts".

| Config | SF@2 | SF@5 | SF@10 | nDCG@10 | Recall@100 | p95 (ms) |
|---|---|---|---|---|---|---|
| bm25 | 0.550 | 0.694 | 0.854 | 0.7393 | 0.9680 | 2.7 |
| hybrid-rrf | **0.626** | **0.842** | 0.932 | 0.8259 | 0.9880 | 118.3 |
| graph-hybrid-ppr | **0.626** | 0.838 | 0.934 | **0.8273** | **0.9960** | 138.5 |

Hybrid is the big step on two-hop questions (+7.6 points SF@2 over BM25). Graph
traversal adds 0.2 points at SF@10 (0.934 vs 0.932) and 0.8 points of Recall@100
(0.9960 vs 0.9880): it mostly adds candidates at depth, not at the top. That is
the honest result on a corpus this small.

### Query-type routing (results/query_routing.json)

`RouterRetriever` searches hybrid once and calls graph expansion only when the
top-2 hybrid scores are within 2 % of the top score. The three modes ran
interleaved on the same queries in one run per dataset:

| Dataset | Config | nDCG@10 | Recall@100 | mean (ms) | p95 (ms) | graph routed |
|---|---|---|---|---|---|---|
| SciFact | hybrid-rrf | 0.7009 | 0.9617 | 214.0 | 455.4 | 0.00% |
| SciFact | graph-hybrid-ppr | 0.7028 | 0.9617 | 406.8 | 722.0 | 100.00% |
| SciFact | router-relative-margin | 0.7048 | 0.9617 | 283.2 | 625.0 | 34.67% |
| HotpotQA-mini | hybrid-rrf | 0.8259 | 0.9880 | 153.2 | 330.3 | 0.00% |
| HotpotQA-mini | graph-hybrid-ppr | 0.8273 | 0.9960 | 261.5 | 400.0 | 100.00% |
| HotpotQA-mini | router-relative-margin | 0.8294 | 0.9920 | 205.5 | 379.7 | 49.60% |

The router beats both fixed modes on nDCG@10 while cutting the graph work to
about a third of SciFact queries and half of HotpotQA queries; the latency
numbers are only comparable within this run. Thresholds from 0.002 to 0.05 all
beat always-graph nDCG@10 on both sets. The gains are small and these are proxy
sets for single-hop and multi-hop, so the router is shipped as a module
(`neuralsearch.hybrid.router.RouterRetriever`), not as a default API mode.

```bash
python benchmarks/evaluate_routing.py --datasets scifact,hotpotqa-mini --margin-threshold 0.02
```

### Answers: citation precision on SciFact (300 queries, hybrid mode)

BEIR has relevance judgments, not reference answers, so the answer layer is
scored on the one question the judgments can settle: **are the documents it cites
the documents the judges marked relevant?**

| Metric | Value |
|---|---|
| answered / refused | 264 / 36 (12 % refused for low coverage) |
| mean citation precision | 0.625 |
| queries with a relevant doc in the evidence | 0.730 |
| mean query-term coverage | 0.698 |
| latency p50 / p95 | 121 ms / 163 ms |

Reading: 73 % of queries put at least one judged-relevant passage into the
numbered evidence, so the rest is a retrieval gap, not a writing gap. Of the
answers, 62.5 % of cited passages are judged relevant, with a 95 % bootstrap
interval of 0.566–0.684 at n = 300; counted over all 300 questions with a refusal
as zero, the figure is 0.550. The earlier version of the writer spread its
sentences over the top three passages by query-term overlap and scored 0.495; a
paired bootstrap on the same questions puts the gain from staying inside the
passage the retriever ranked first at +0.114 (95 % CI +0.082 to +0.148, 83 wins,
21 losses). A lower-ranked passage that happens to share more words is usually
not the document the judges marked.

Refusals are not evenly caused: 17 of the 36 had a judged-relevant passage in the
evidence and were rejected by the coverage check alone, 11 lost it in the
evidence window, 8 never retrieved one. Definitions, the dev/test split and the
word-form limitation ("reduces" does not match "reduce") are in
`docs/EVALUATION.md`. Faithfulness of the prose is **not** measured: there is no
reference answer set, and the scripts say so in every record they write.

The word-form gap was then tested directly (`benchmarks/evaluate_stemming.py`,
`results/scifact/coverage_stemming.json`): matching coverage on Snowball stems
would answer 16 of the 36 refusals, but those newly answered queries average
0.3125 citation precision and answered precision falls from 0.625 to 0.606. More
answers at lower precision fails the rule set for the change, so the whole-word
matcher and the 0.5 threshold stay.

```bash
python benchmarks/evaluate_answers.py --dataset scifact --queries 300 --mode hybrid
python benchmarks/analyse_answers.py --dataset scifact --queries 300 --mode hybrid
```

### Recall vs QPS

![Recall vs QPS](results/recall_qps.png)

SciFact vectors (5,183), 60 queries, exact flat search as truth, `M=32`,
`efConstruction=200`, `efSearch` swept:

| Backend | ef=10 | ef=40 | ef=80 | ef=160 | Build (s) |
|---|---|---|---|---|---|
| own HNSW (C++, AVX2) | 0.9650 / 5259 qps | 0.9967 / 2215 | 1.0000 / 1600 | 1.0000 / 1074 | 1.1 |
| own HNSW (Python) | 0.9667 / 292 qps | 0.9983 / 125 | 1.0000 / 89 | 1.0000 / 55 | 261.0 |
| hnswlib | 0.9100 / 4254 qps | 0.9850 / 2368 | 0.9967 / 1522 | 1.0000 / 1189 | 0.7 |
| FAISS HNSW | 0.9117 / 4304 qps | 0.9883 / 2183 | 0.9983 / 1731 | 1.0000 / 957 | 1.1 |

Reading: the same graph, two constants. The Python core is a faithful reference
and 18x slower per query than the compiled one at `ef=80` (89 vs 1600 qps). The
C++ core (MSVC, AVX2, same algorithm, same seed) seats next to hnswlib on speed
(1600 vs 1522 qps at `ef=80`) with higher recall, and it reaches recall 1.0 at
`ef=80` while hnswlib needs `ef=160`. Two caveats: the index is small (5,183
vectors), so the Python-side call overhead inside hnswlib's `knn_query` is a large
share of its time, and these numbers are from one process on one laptop. Query
rates in this sweep move by up to 2x between runs on the same code, so compare
rows within a run, not across runs. The build is now parallel and close to
hnswlib's: 1.1 s against 0.7 s. Each insert batch runs on all hardware threads
by default (`threads = 0`) with 512 node-lock stripes, and is sorted by level,
highest first, so the parallel graph keeps the recall of the sequential one;
`threads = 1` reproduces the sequential graph exactly. The profile behind this
(76 % of the build in distance evaluations) is in `docs/PROGRESS.md`, sections
T3 and T3b.

## Quickstart

```bash
git clone https://github.com/Rameshwor34/neuralsearch-graphrag
cd neuralsearch-graphrag
python -m venv .venv
.venv/Scripts/pip install -e ".[dev,dense,rerank,graph,api]"   # Windows
# .venv/bin/pip install -e ".[dev,dense,rerank,graph,api]"     # Linux/macOS

# optional: compile the C++ HNSW core (needs CMake + a C++17 compiler)
python scripts/build_cpp.py

# one command: downloads data, builds indexes, writes results/TABLES.md and plots
python benchmarks/run_benchmark.py --all

# API + demo UI on http://127.0.0.1:8000
python -m uvicorn neuralsearch.api.main:app --host 127.0.0.1 --port 8000
```

PowerShell equivalents live in `scripts/*.ps1` (`scripts/benchmark.ps1`), and the
`Makefile` wraps the same steps (`make install`, `make test`, `make benchmark`,
`make api`, `make cpp`).

The core package needs only numpy, scipy, requests and tqdm. Everything heavy is
an extra, so you install only what a mode needs:

| Extra | Pulls in | Needed for |
|---|---|---|
| `dense` | torch, sentence-transformers, faiss-cpu, hnswlib | dense retrieval and the ANN comparison |
| `rerank` | sentence-transformers, torch | the cross-encoder mode |
| `graph` | networkx, spaCy | GraphRAG, communities, routing |
| `splade` | torch, transformers | learned sparse retrieval |
| `api` | FastAPI, uvicorn, httpx, python-multipart | the service and demo UI |
| `ui` | Playwright | browser tests of the demo page |
| `dev` | pytest, hypothesis, ruff, mypy, rank_bm25, snowballstemmer, matplotlib, pandas, beir | tests, lint and benchmark reports |

Without the C++ extension the stack falls back to the pure-Python HNSW
(`neuralsearch.hnsw.selector.get_hnsw_class("auto")`), so nothing needs a
compiler to run.

Docker: `docker compose up --build` serves the API on port 8000 with `data/` and
`cache/` mounted, so downloads and embeddings survive restarts. Details are in
`docs/DEPLOY.md`.

## API

| Endpoint | Purpose |
|---|---|
| `POST /search` | `{query, mode, k}` with `mode` in `bm25, dense, hybrid, rerank, graph` |
| `POST /answer` | retrieval plus an answer with `[n]` citations and a coverage score |
| `POST /compare` | same query through several modes at once (demo UI uses this) |
| `GET /explain` | score and rank per mode for one document, plus the graph path |
| `GET /communities` | Louvain communities of the entity graph with summaries |
| `GET /modes` | the modes the service knows and the ones loaded right now |
| `GET /health` | uptime, counters, loaded modes |
| `GET /metrics` | Prometheus text exposition |

The service is configured by environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `NEURALSEARCH_DATASET` | `scifact` | BEIR dataset to load |
| `NEURALSEARCH_MODEL` | `bge-small-en-v1.5` | dense encoder |
| `NEURALSEARCH_DEVICE` | `auto` | `cpu`, `cuda` or `auto` |
| `NEURALSEARCH_LLM` | empty (extractive) | `ollama` for local LLM prose |
| `NEURALSEARCH_DATA`, `NEURALSEARCH_CACHE` | `data/`, `cache/` | where datasets and embeddings are kept |

## Answers with citations

`src/neuralsearch/rag/` turns ranked passages into an answer that can be checked:

* Every passage is numbered and printed as evidence with its `doc_id`, rank and
  score. Near-duplicate passages are dropped (token Jaccard overlap ≥ 0.85), and
  the evidence stops at 6 passages or 6,000 characters.
* The default generator is **extractive** and stays inside the passage the
  retriever ranked first: up to three of its sentences that share content terms
  with the query, in the passage's own order, each with its `[n]` marker. Only if
  that passage shares no term with the query does it fall back to the best
  sentences elsewhere in the evidence. Staying in the top passage raised citation
  precision from 0.495 to 0.625 (see Results). It is deterministic, needs no
  model and no network.
* `NEURALSEARCH_LLM=ollama` switches to a local model (`llama3.2` by default). The
  prompt allows only the numbered passages, and markers that point at a passage
  we did not send are stripped. An answer with no valid marker is not shown: the
  extractive answer is returned instead.
* **Coverage** reports the share of query content terms that appear in the
  evidence. Below 50 % the answer is "no supporting evidence found", not a top-1
  guess, and the response says why.

```bash
curl -s -X POST http://127.0.0.1:8000/answer \
  -H 'Content-Type: application/json' \
  -d '{"query": "does aspirin reduce the risk of heart attack", "mode": "hybrid"}'
```

## Repo layout

```
src/neuralsearch/
  data/      BEIR download, cache, checksum
  lexical/   own BM25, its retriever adapter, optional SPLADE encoder and retriever
  dense/     encoder, vector index backends (flat, FAISS, hnswlib, own HNSW)
  hybrid/    RRF and weighted fusion, margin-based query router
  rerank/    cross-encoder reranker
  hnsw/      pure-Python HNSW, backend selector (C++ when built)
  graph/     entities, bipartite graph, communities, PageRank retrieval
  rag/       evidence builder, cited extractive answers, optional local LLM,
             citation-precision evaluation
  eval/      metrics and latency statistics
  bench/     benchmark pipeline
  api/       FastAPI service and static demo UI
cpp/hnsw/    C++ core (CMake + pybind11, AVX2 when available) and build profiler
benchmarks/  one-command benchmark, answer, routing, SPLADE, stemming and
             extractor evaluations, report and plot generators
integrations/shopassist/  Chroma-shaped adapter and before/after evaluation
scripts/     C++ build, HNSW profiling, sweep, UI capture, environment setup
results/     JSON records of every run, TABLES.md and the recall/QPS plot
tests/       unit, property, parity, API and browser tests
docker/      service image (used by docker-compose.yml)
docs/        math notes, architecture, testing, evaluation, progress log,
             roadmap, deployment, write-up
```

## Tests and CI

```bash
python -m pytest                       # full suite
python -m ruff check src tests benchmarks
python -m mypy src
```

[CI](.github/workflows/ci.yml) runs ruff, mypy and pytest with coverage on Python
3.10 and 3.12 for every push and pull request to `main`. It installs only the CPU
dependencies (`.[api]` plus numpy, scipy, networkx and the test tools), so no
model, GPU or network download is needed.

With that install the suite collects 131 tests: **120 pass and 11 skip**. The
skips are deliberate guards for optional parts that CI does not install: 6 C++
core tests (extension not built), 2 report-plot tests (matplotlib), 1 spaCy
extractor test, 1 SPLADE pooling test (torch) and the Playwright UI module. With
the C++ core built and the `dev`, `graph`, `splade` and `ui` extras installed
they run too. What each test file covers is listed in
[`docs/TESTING.md`](docs/TESTING.md).

## Reproducibility

* Seeds fixed in `neuralsearch.config.set_seed`; HNSW level sampling is seeded
  per index.
* Every result record carries `git_sha`, `git_dirty`, seed, hardware and the
  command. `results/TABLES.md` is regenerated from those records.
* Datasets and embeddings are cached under `data/` and `cache/` (gitignored) and
  rebuilt by scripts; indexes never enter git.
* Non-determinism is limited to GPU kernels and hnswlib/FAISS internal threading;
  this is recorded rather than hidden.

## Roadmap

Done since v1.0: the parallel C++ build, query routing, SPLADE fusion, citation
precision and the extractor and stemming studies (see Milestones). What is still
open, with what blocks it. Details are in
[`docs/DEVELOPMENT_ROADMAP.md`](docs/DEVELOPMENT_ROADMAP.md).

* **Incremental ingestion** — not started. Content hashing per document and
  append-only updates to BM25 postings, vectors and the graph, with a deletion
  path. Success: one new document changes fewer than 1 % of index entries and
  ranks the same as a full rebuild.
* **Answer faithfulness** — blocked on data. Citation precision is measured;
  faithfulness needs a reference question/answer set or a fixed-judge protocol.
* **FiQA dense and hybrid** — blocked on hardware: about 6 hours of CPU encoding;
  minutes on a GPU with the same script.
* **Graph on FiQA** — measured as not worth building with `en_core_web_sm`
  (about 1.9 hours for a +0.001 nDCG move on SciFact). Revisit with a faster or
  better extractor.
* **HNSW thread sweep** — rerun the synthetic sweep on an idle machine to check
  whether the slowdown above 8 threads is gone. Real SciFact vectors already
  favour all 20 threads.
* ColBERT-style late interaction as another fusion member, and a larger corpus
  (MS MARCO passage subset) behind the same interface.

## References

* Cormack, Clarke, Buettcher. *Reciprocal Rank Fusion outperforms Condorcet and
  individual rank learning methods.* SIGIR 2009.
* Malkov, Yashunin. *Efficient and robust approximate nearest neighbor search
  using Hierarchical Navigable Small World graphs.* [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)
* Edge et al. *From Local to Global: A Graph RAG Approach to Query-Focused
  Summarization.* [arXiv:2404.16130](https://arxiv.org/abs/2404.16130)
* Thakur et al. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of
  Information Retrieval Models.* [beir-cellar/beir](https://github.com/beir-cellar/beir)
* [hnswlib](https://github.com/nmslib/hnswlib), [FAISS](https://github.com/facebookresearch/faiss), [sbert.net](https://sbert.net)

## Write-up

The 1,500-word technical write-up is in [`docs/WRITEUP.md`](docs/WRITEUP.md).
