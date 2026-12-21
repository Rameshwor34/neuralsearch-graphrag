<div align="center">

# NeuralSearch + GraphRAG

[**Open website**](https://rameshwor34.github.io/neuralsearch-graphrag/)

**A retrieval stack built from parts and measured end to end:**
own BM25, own HNSW in Python and C++, dense and learned-sparse encoders,
fusion, reranking, a GraphRAG layer, a query router and cited answers.

[![CI](https://github.com/Rameshwor34/neuralsearch-graphrag/actions/workflows/ci.yml/badge.svg)](https://github.com/Rameshwor34/neuralsearch-graphrag/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![C++17](https://img.shields.io/badge/C%2B%2B17-pybind11-00599C?logo=cplusplus&logoColor=white)](cpp/hnsw)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/deploy-Docker-2496ED?logo=docker&logoColor=white)](docker-compose.yml)
[![Tests](https://img.shields.io/badge/tests-463%20passed%20%C2%B7%205%20skipped-brightgreen)](#tests-and-ci)
[![License: BSL 1.1](https://img.shields.io/badge/license-BSL%201.1-orange)](LICENSE)

[Architecture](#architecture) ·
[Results](#results) ·
[Quickstart](#quickstart) ·
[API](#api) ·
[Write-up](docs/WRITEUP.md) ·
[Roadmap](#roadmap)

</div>

---

## Overview

Retrieval quality caps every RAG and agent system. Most projects treat the vector
database as a black box, then tune prompts to work around bad retrieval. This
project builds the whole retrieval stack from parts and **measures every
configuration instead of guessing**.

A vector index is one point in a design space. Lexical matching wins on rare
terms and exact identifiers; dense matching wins on paraphrase; fusion wins where
either alone is brittle; a cross-encoder wins on the top-10; a graph wins when
the answer needs two passages that share no words. Each step costs something in
latency, memory or build time. The only way to choose is to measure on a fixed
corpus with fixed queries and fixed seeds.

### At a glance

| | Result | Source |
|---|---|---|
| Best SciFact nDCG@10 | **0.7192** dense + SPLADE RRF (dense alone 0.7127, BM25 0.6611; the gain over dense is inside the CI) | [`splade_comparison.json`](results/scifact/splade_comparison.json) |
| Own C++ HNSW | recall **1.0000** at `ef=80`, 1600 qps (hnswlib 0.9967, 1522 qps) | [`hnsw_sweep.json`](results/scifact/hnsw_sweep.json) |
| Parallel C++ build | 11.7 s → **1.02 s** on SciFact vectors (hnswlib 0.65 s) | [`docs/PROGRESS.md`](docs/PROGRESS.md#t3b-closing-the-gap-to-hnswlib-2026-12-13) |
| Multi-hop (HippoRAG 2 sets) | Recall@5 85.3 / 70.8 / 52.4 on HotpotQA / 2Wiki / MuSiQue; graph title links lift 2Wiki Recall@100 **82.1 → 98.0**, which a reranker turns into +1.0 nDCG@10 (p 0.0006) | [`RUN_2026-12-16.md`](results/multihop/RUN_2026-12-16.md) |
| Weighted fusion | FiQA nDCG@10 **0.3504 → 0.4139** (dense 0.4035); beats dense on all three multi-hop sets, Holm p ≤ 0.0006 | [Fusion weights](#fusion-weights) |
| Query router | no learned or margin router beats always-hybrid on 3 × 1,000 questions (Holm p > 0.05); a perfect router would gain ≤ 0.5 points | [Query routing](#query-routing) |
| Cited answers | citation precision **0.625** (95 % CI 0.566–0.684), 12 % refused | [`answer_eval.json`](results/scifact/answer_eval.json) |
| Reranker choice | the MS MARCO cross-encoder **lowers** SciFact nDCG@10 (0.6954 vs 0.7009 hybrid); `bge-reranker-base` raises it to **0.7178**, at 19.8 s p95 per query on CPU | [`RUN_2026-12-16.md`](results/scifact/RUN_2026-12-16.md) |

## Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Demo UI](#demo-ui)
- [Results](#results)
- [Answers with citations](#answers-with-citations)
- [Quickstart](#quickstart)
- [API](#api)
- [Tests and CI](#tests-and-ci)
- [Repository layout](#repository-layout)
- [Reproducibility](#reproducibility)
- [Milestones](#milestones)
- [Roadmap](#roadmap)
- [Documentation](#documentation)
- [Licence](#licence)
- [Third-party models and data](#third-party-models-and-data)
- [References](#references)

## Architecture

### System overview

```mermaid
flowchart LR
    subgraph OFF["Offline: build once, cache"]
        direction TB
        BEIR[("BEIR / HotpotQA<br/>corpus, queries, qrels")]
        POST["BM25 postings<br/>numpy arrays"]
        EMB["Embeddings<br/>cached .npy"]
        SPC["SPLADE vectors<br/>CSR matrix"]
        KG["Entity-passage graph<br/>TF-IDF edges, Louvain"]
        BEIR --> POST
        BEIR --> EMB
        BEIR --> SPC
        BEIR --> KG
    end

    subgraph RET["Query time: retrieval"]
        direction TB
        Q(["Query"])
        BM["BM25<br/>own inverted index"]
        ENC["Encoder<br/>bge-small / e5-small"]
        ANN["ANN index<br/>flat · FAISS · hnswlib · own HNSW"]
        SP["SPLADE<br/>sparse dot product"]
        RRF{{"Weighted fusion<br/>min-max, dense 0.7"}}
        RR["Cross-encoder<br/>rerank"]
        RT{"Router<br/>top-2 margin"}
        GR["GraphRAG<br/>k-hop + personalised PageRank"]
        Q --> BM
        Q --> ENC --> ANN
        Q -.-> SP
        BM --> RRF
        ANN --> RRF
        SP -.-> RRF
        RRF --> RR
        RRF --> GR
        RRF -.-> RT
        RT -. "near-tied" .-> GR
    end

    subgraph SRV["Answer and serve"]
        direction TB
        ANS["Answerer<br/>evidence, coverage, citations"]
        API["FastAPI<br/>/search /answer /compare /explain"]
        UI["Demo UI"]
        ANS --> API --> UI
    end

    POST -.-> BM
    EMB -.-> ANN
    SPC -.-> SP
    KG -.-> GR
    RR --> ANS
    GR --> ANS
    RRF --> ANS

    classDef store fill:#eef2ff,stroke:#6366f1,color:#1e1b4b
    classDef opt fill:#fff7ed,stroke:#f97316,color:#431407,stroke-dasharray:4 3
    classDef serve fill:#ecfdf5,stroke:#10b981,color:#064e3b
    class POST,EMB,SPC,KG,BEIR store
    class SP,RT opt
    class ANS,API,UI serve
```

Blue boxes are cached artefacts, orange dashed boxes are optional modules
([`lexical/splade.py`](src/neuralsearch/lexical/splade.py),
[`hybrid/router.py`](src/neuralsearch/hybrid/router.py)) and green boxes serve
the answer. The optional modules are measured in the [results](#results) but are
not API modes, because their gains are small or their cost is high.

### One request through `POST /answer`

```mermaid
sequenceDiagram
    autonumber
    actor U as Client / UI
    participant API as FastAPI
    participant S as SearchService
    participant R as Retriever (mode)
    participant A as Answerer
    U->>API: POST /answer {query, mode, k}
    API->>API: validate body (pydantic)
    API->>S: answer(query, mode, k)
    S->>R: search(query, k)
    R-->>S: ranked (doc_id, score) pairs
    S->>A: build evidence
    A->>A: number passages, drop near-duplicates, cap at 6 passages / 6,000 chars
    A->>A: coverage = share of query terms in the evidence
    alt coverage below 50 %
        A-->>S: refusal with the reason
    else enough evidence
        A->>A: extractive answer from the top passage (or Ollama)
        A->>A: keep only markers that point at real evidence
        A-->>S: answer, citations, evidence
    end
    S-->>API: JSON with latency and counters
    API-->>U: 200 OK
```

### Graph retrieval

```mermaid
flowchart LR
    S["Seed passages<br/>top 30 from the base retriever"] --> N["k-hop neighbourhood<br/>2 hops, capped at 2,000 nodes"]
    N --> P["Personalised PageRank<br/>alpha 0.85, restarts on the seeds"]
    P --> F{{"RRF with the seed ranking"}}
    S --> F
    F --> O(["Graph ranking"])
```

Every retriever speaks one protocol
([`retrieval.py`](src/neuralsearch/retrieval.py)), so the benchmark, the API, the
answerer and the tests share one code path and a new mode is a new class:

```python
class Retriever(Protocol):
    name: str
    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]: ...
    def stats(self) -> dict[str, Any]: ...
```

Module-by-module detail is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Tech stack

| Layer | Choice |
|---|---|
| Lexical | Own Okapi BM25, inverted index with numpy postings ([derivation](docs/math/bm25.md)), Unicode tokenizer for any script |
| Learned sparse | Optional SPLADE ([`naver/splade_v2_distil`](https://huggingface.co/naver/splade_v2_distil)), CSR sparse dot product |
| Dense | [sentence-transformers](https://www.sbert.net/) with [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) and [e5-small-v2](https://huggingface.co/intfloat/e5-small-v2), or [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) for other languages, fp16 on GPU |
| ANN | [FAISS](https://github.com/facebookresearch/faiss) (flat, HNSW), [hnswlib](https://github.com/nmslib/hnswlib), and own HNSW in Python and C++/[pybind11](https://github.com/pybind/pybind11) with a multi-threaded build ([notes](docs/math/hnsw.md)) |
| Fusion | Reciprocal rank fusion and weighted score fusion ([notes](docs/math/rrf.md)) |
| Routing | `RouterRetriever`: graph expansion only when the top-2 hybrid scores are within 2 % |
| Rerank | [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) by default, or [`BAAI/bge-reranker-base`](https://huggingface.co/BAAI/bge-reranker-base) through `NEURALSEARCH_RERANK_MODEL`; English only |
| Graph | [spaCy](https://spacy.io/) entities, [networkx](https://networkx.org/) bipartite graph, Louvain communities, personalised PageRank ([notes](docs/math/graphrag.md)) |
| Answer | Evidence builder with `[n]` citations; extractive from the top-ranked passage, optional local [Ollama](https://ollama.com/) prose |
| Service | [FastAPI](https://fastapi.tiangolo.com/), Docker, Prometheus-style `/metrics` |
| Eval | Own nDCG@10, Recall@100, MRR, p95 latency, index size, build time; citation precision with paired bootstrap CIs |

<details>
<summary><b>The math in one line each</b></summary>

- **BM25**: probabilistic relevance model, term-frequency saturation via `k1`,
  length normalisation via `b`, Lucene idf form. [`docs/math/bm25.md`](docs/math/bm25.md)
- **RRF**: `sum w_r / (k + rank_r(d))`, scale-free fusion with a `k` that damps
  the head. [`docs/math/rrf.md`](docs/math/rrf.md)
- **HNSW**: geometric level sampling `floor(-ln U / ln M)`, heuristic neighbour
  selection, `efSearch` as the recall/latency dial. [`docs/math/hnsw.md`](docs/math/hnsw.md)
- **GraphRAG**: entity-passage bipartite graph with TF-IDF edge weights,
  multi-hop search as personalised PageRank over the seed neighbourhood.
  [`docs/math/graphrag.md`](docs/math/graphrag.md)

</details>

## Demo UI

<p align="center">
  <img src="docs/screenshots/ui-answer.png" alt="Cited answer with evidence cards" width="90%">
</p>

One query returns a cited answer, every mode side by side, the graph explanation
behind the top hit and the entity communities. Each `[n]` marker in the answer is
a link to the evidence card it came from; clicking it scrolls to that card and
highlights it as used.

<p align="center">
  <img src="docs/screenshots/ui-communities.png" alt="Entity communities panel" width="90%">
</p>

The screenshots come from the running service
([`scripts/capture_ui.py`](scripts/capture_ui.py)). The interaction checks are
automated in [`tests/test_ui_smoke.py`](tests/test_ui_smoke.py):
[Playwright](https://playwright.dev/python/) drives Chromium against an
in-process stub server (no model, no data, no network) and covers the normal
answer, the citation jump, the refusal badge, an empty query, an over-long query
and the communities panel.

<details>
<summary><b>What the browser run found and fixed</b></summary>

- Form validation errors used to be dumped into the status line as raw JSON; now
  they read as a sentence such as `query: String should have at least 1 character`.
- A failed query used to leave the previous answer on screen; now it is hidden.
- The health chip stayed on "cold start" until a page reload; now it refreshes
  after every successful query.

One limitation stays: the demo's own example query, *does aspirin reduce the risk
of heart attack*, is refused at 40 % coverage although the corpus has on-topic
passages. The corpus says "reduces", the query says "reduce", and coverage
compares literal word forms. It is measured, not hidden: see
[`docs/WRITEUP.md`](docs/WRITEUP.md) §5 and the
[stemming study](#answers-citation-precision-on-scifact).

```bash
python -m pip install -e ".[ui]" && python -m playwright install chromium
python -m pytest tests/test_ui_smoke.py
```

</details>

## Results

Numbers below are generated by `python benchmarks/run_benchmark.py --all` and
summarised in [`results/TABLES.md`](results/TABLES.md), except the SPLADE,
routing and answer tables, which come from
[`evaluate_splade.py`](benchmarks/evaluate_splade.py),
[`evaluate_routing.py`](benchmarks/evaluate_routing.py) and
[`evaluate_answers.py`](benchmarks/evaluate_answers.py). Every cell comes from a
JSON file under [`results/`](results) that records the command, seed, git SHA
and hardware.

### SciFact

[BEIR](https://github.com/beir-cellar/beir) SciFact: 5,183 documents, 300 test
queries, CPU run.

| Config | nDCG@10 | Recall@100 | MRR@10 | p95 (ms) | Index (MB) |
|---|---:|---:|---:|---:|---:|
| bm25 | **0.6611** | 0.8852 | 0.6304 | 3.9 | 11.3 |
| dense-bge-small-flat | **0.7127** | 0.9417 | 0.6822 | 164.2 | 8.0 |
| dense-bge-small-hnswlib | 0.7127 | 0.9417 | 0.6822 | 135.0 | 9.3 |
| dense-bge-small-own-hnsw (C++) | 0.7127 | 0.9417 | 0.6822 | 124.4 | 10.1 |
| dense-bge-small-own-hnsw (Python) | 0.7127 | 0.9417 | 0.6822 | 128.1 | 10.1 |
| hybrid-rrf | 0.7009 | 0.9617 | 0.6657 | 39.3 | — |
| hybrid-rrf-rerank † | 0.6954 | 0.9463 | 0.6636 | 11389.3 | — |
| hybrid-rrf-rerank, `bge-reranker-base` ‡ | **0.7178** | 0.9463 | **0.6843** | 19807.3 | — |
| graph-hybrid-ppr | 0.7028 | 0.9617 | 0.6697 | 364.0 | — |

† The rerank row is from the 2026-12-11 run: at 11 s per query it needs its own
session. Every other row was measured in one run on 2026-12-12 with the C++ core
built. p95 in the dense rows is dominated by query encoding (about 120 ms) rather
than by the index, so the honest index comparison is the
[recall vs QPS sweep](#recall-vs-qps), which runs all four backends in one
process on the same vectors.

‡ Measured on 2026-12-16 by the [benchmark workflow](.github/workflows/benchmark.yml)
on a GitHub runner (4-core Xeon Platinum 8573C, no GPU),
[run 49813041238](https://github.com/Rameshwor34/neuralsearch-graphrag/actions/runs/49813041238). The same run reproduced the other rows: dense 0.7127
exactly, hybrid 0.7013 (0.7009 above) and BM25 0.6618 (0.6611 above). Details
are in [`results/scifact/RUN_2026-12-16.md`](results/scifact/RUN_2026-12-16.md).

> [!NOTE]
> **Three findings.**
> - Dense beats BM25 by 5 points of nDCG@10, and every ANN backend matches exact
>   search on nDCG@10 and Recall@100 at `efSearch=64`.
> - **The default cross-encoder made SciFact worse** (0.6954 vs 0.7009 hybrid,
>   0.7127 dense). MiniLM trained on MS MARCO prefers web-style passages; on
>   biomedical claim verification it demotes correct abstracts. It also costs
>   11.4 s per query on this CPU at depth 50. A stronger reranker fixes the
>   ranking: `bge-reranker-base` reaches **0.7178**, 1.7 points over hybrid and
>   0.5 over dense, but at 19.8 s p95 per query on 4 CPU cores it is for GPU
>   deployments (`NEURALSEARCH_RERANK_MODEL=BAAI/bge-reranker-base`). The 0.5-point
>   gain over dense is the size the SPLADE comparison below found inside its
>   confidence interval; this run did not compute one.
> - The graph helps nDCG slightly over hybrid (0.7028 vs 0.7009) at 9x the
>   latency, and ties hybrid on Recall@100 (0.9617) after the entity filter in
>   [`docs/WRITEUP.md`](docs/WRITEUP.md). The default blank extractor stays:
>   `en_core_web_sm` adds 0.001 nDCG@10 (0.7038) with the same Recall@100 and is
>   25x slower to build
>   ([`graph_extractor_comparison.json`](results/scifact/graph_extractor_comparison.json)).

### Learned sparse fusion

[`neuralsearch.lexical.splade`](src/neuralsearch/lexical/splade.py) encodes text
into a sparse vocabulary vector (`log1p(relu(logits))` max-pooled over tokens) and
searches a CSR document matrix. An interleaved run on the same 300 SciFact
queries added it as an RRF member
([`splade_comparison.json`](results/scifact/splade_comparison.json);
`naver/splade_v2_distil`, 256 tokens, CPU, 2026-12-15):

| Config | nDCG@10 | Recall@100 | MRR@10 | mean (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|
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
(2,016,960 nonzeros, 16.2 MB) and about 2.3x the dense mean latency. It is an
optional module, not an API default.

<details>
<summary>Reproduce</summary>

```bash
python -m pip install -e ".[splade]"
python benchmarks/evaluate_splade.py --datasets scifact \
  --splade-model naver/splade_v2_distil --max-length 256 --threads 20
```

</details>

### FiQA

BEIR FiQA: 57,638 documents, 648 test queries. Measured on 2026-12-16 by the
[benchmark workflow](.github/workflows/benchmark.yml) on a GitHub-hosted runner
(4-core Intel Xeon Platinum 8573C, no GPU), [run 49813037854](https://github.com/Rameshwor34/neuralsearch-graphrag/actions/runs/49813037854). The
full log excerpt is in [`results/fiqa/RUN_2026-12-16.md`](results/fiqa/RUN_2026-12-16.md).

| Config | nDCG@10 | Recall@100 | MRR@10 | p95 (ms) | Index (MB) |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.2321 | 0.4938 | 0.2865 | 3.0 | 83.0 |
| dense-bge-small-flat | **0.4035** | **0.6963** | **0.4879** | 139.3 | 88.5 |
| dense-bge-small-hnswlib | 0.4017 | 0.6861 | 0.4871 | 20.3 | 103.3 |
| dense-bge-small-own-hnsw (C++) | 0.4024 | 0.6939 | 0.4866 | 21.4 | 123.4 |
| hybrid-rrf | 0.3504 | 0.6828 | 0.4246 | 138.8 | — |
| hybrid-rrf-rerank | 0.3744 | 0.6209 | 0.4447 | 2530.0 | — |

On FiQA, **dense retrieval alone is best**. BM25 is far weaker here than on
SciFact (0.23 against 0.40), and plain RRF gives it equal weight, so hybrid
loses 5.3 points of nDCG@10 to dense. The MS MARCO cross-encoder wins back 2.4
of those points over hybrid but still sits below dense, at 2.5 s p95 per query
on CPU. As on SciFact, neither fusion nor reranking beats dense alone. The
own C++ HNSW keeps 99.7 % of the flat nDCG@10 at about a sixth of its p95,
and slightly beats hnswlib on recall at the default `ef`.

Encoding the corpus took about 43 minutes on the runner's 4 cores. The earlier
laptop BM25 run (0.2322 nDCG@10) agrees with this one, and both match the
published BEIR baseline (~0.236). To rerun it, open **Actions → Benchmark →
Run workflow** with datasets `fiqa`, or locally:

```bash
python benchmarks/run_benchmark.py --datasets fiqa --modes bm25,dense,hybrid,rerank --skip-graph
```

### Multi-hop: HotpotQA, 2Wiki and MuSiQue (HippoRAG 2 sets)

The 1,000-question sets and full corpora released with
[HippoRAG 2](https://arxiv.org/abs/2502.14802) (9,811 / 6,119 / 11,654 passages), prepared by
[`scripts/prepare_multihop.py`](scripts/prepare_multihop.py) from a pinned Hub revision; every
gold passage matched. Same questions and corpora as the paper, so our numbers sit next to
theirs. Recall@5 is the paper's headline metric.

| Recall@5 (%) | HotpotQA | 2Wiki | MuSiQue |
|---|---:|---:|---:|
| BM25, published | 74.8 | 65.3 | 43.5 |
| BM25, ours | 71.2 | 67.7 | 43.2 |
| dense `bge-small-en-v1.5`, ours | **85.9** | 70.8 | 50.6 |
| hybrid-rrf, ours | 85.3 | 70.8 | **52.4** |
| graph-hybrid-ppr + title links, ours | 85.3 | **71.2** | 52.3 |
| NV-Embed-v2 (7B), published | 94.5 | 76.5 | 69.7 |
| HippoRAG 2 (7B embedder + Llama-3.3-70B graph), published | 96.3 | 90.4 | 74.7 |

Our BM25 lands within 3.6 points of the published BM25, which checks the data. A 33M-parameter
encoder on a CPU is 10 to 20 points behind 7B systems at the top five.

The graph earns its keep deeper down. Linking each passage to the entity that names it (its
title) costs no model and no LLM:

| Recall@100 (%) | HotpotQA | 2Wiki | MuSiQue | p95 (ms) |
|---|---:|---:|---:|---:|
| hybrid-rrf | 97.8 | 82.1 | 81.1 | ~125 |
| graph-hybrid-ppr | 99.1 | 90.5 | 87.8 | ~150–190 |
| graph-hybrid-ppr + title links | **99.5** | **98.0** | **88.9** | ~150–190 |

At nDCG@10 graph and hybrid differ by at most 0.2 points on any set (ties under a paired
randomisation test where measured). The wider pool pays once a reranker reads the top 100:

| nDCG@10, MiniLM reranker at depth 100 | HotpotQA | 2Wiki | MuSiQue |
|---|---:|---:|---:|
| hybrid-rrf + rerank | 0.8620 | 0.7710 | 0.6314 |
| graph + title links + rerank | **0.8624** | **0.7814** | **0.6333** |
| paired test, Holm p | not run | 0.0006 | 0.0034 |

The gain follows how much the graph widens the pool: +1.0 point on 2Wiki, +0.2 on MuSiQue, none
on HotpotQA, where hybrid already finds 97.8% of the gold passages. Reranking 100 candidates
costs 3 to 5 s per query on four CPU cores. Full tables, significance and run ids:
[`results/multihop/RUN_2026-12-16.md`](results/multihop/RUN_2026-12-16.md).

```bash
python scripts/prepare_multihop.py --sets hotpotqa,2wikimultihopqa,musique --limit 1000
python benchmarks/run_benchmark.py --datasets hotpotqa-1k,2wiki-1k,musique-1k \
    --modes bm25,dense,hybrid,graph --skip-ann --title-links
```

### Query routing

[`RouterRetriever`](src/neuralsearch/hybrid/router.py) calls graph expansion only when the top
hybrid scores are close, and
[`LearnedRouterRetriever`](src/neuralsearch/hybrid/learned_router.py) predicts the graph's gain
from query features or from cheap post-retrieval features (score margins, how well the top
passages link in the graph). [`benchmarks/router_study.py`](benchmarks/router_study.py) tests
them with 5-fold cross-validation on the 1k sets.

| nDCG@10 | always-hybrid | always-graph | perfect router (graph share) | best learned router |
|---|---:|---:|---:|---:|
| HotpotQA | 0.8454 | 0.8432 | 0.8494 (7 %) | 0.8454 |
| 2Wiki | 0.7741 | 0.7742 | 0.7774 (4 %) | 0.7741 |
| MuSiQue | 0.5735 | 0.5734 | 0.5782 (9 %) | 0.5731 |

No router differs from always-hybrid (Holm p > 0.05). Even a perfect router gains at most half a
point, because the graph rarely changes the top ten. An earlier 250-question run showed the
margin router ahead by 0.2 to 0.4 points; at 1,000 questions with significance tests that gain
is gone, and the router stays an opt-in module.

### Fusion weights

Plain RRF gives BM25 and dense equal say. Where BM25 is weak, as on FiQA, that drags hybrid
below dense alone. [`benchmarks/fusion_study.py`](benchmarks/fusion_study.py) learns the dense
weight on four folds and tests it on the fifth (5-fold cross-validation, so no query is scored by
a weight it helped pick), for RRF and for min-max score fusion (CC).

| nDCG@10 | dense | RRF equal | RRF tuned | CC equal | CC tuned | dense weight picked (CC) |
|---|---:|---:|---:|---:|---:|---|
| SciFact | 0.7127 | 0.7013 | 0.7090 | 0.7267 | 0.7240 | 0.6–0.7 |
| FiQA | 0.4035 | 0.3504 | 0.4104 | 0.3811 | **0.4139** | 0.7–0.8 |
| NFCorpus | 0.3455 | 0.3532 | 0.3531 | 0.3506 | 0.3532 | 0.6–0.8 |
| HotpotQA (1k) | 0.8590 | 0.8454 | 0.8661 | 0.8625 | **0.8700** | 0.6–0.8 |
| 2Wiki (1k) | 0.7750 | 0.7741 | 0.7789 | 0.7784 | **0.7830** | 0.7 |
| MuSiQue (1k) | 0.5554 | 0.5735 | 0.5796 | 0.5946 | **0.5983** | 0.6 |

Weighted fusion closes the FiQA gap (0.3504 → 0.4139, +1.05 points over dense, Holm p 0.015)
and beats dense on every multi-hop set, significantly (Holm p ≤ 0.0006; +4.3 points on MuSiQue).
On SciFact and NFCorpus the differences are within noise. The
picked weight sits between 0.6 and 0.8 everywhere, so the service now fuses with CC at a fixed
dense weight of 0.7 (`NEURALSEARCH_HYBRID_FUSION`, `NEURALSEARCH_HYBRID_DENSE_WEIGHT`). The
benchmark tables above keep their `hybrid-rrf` rows, which are equal-weight RRF. Run ids and
every test: [`results/multihop/RUN_2026-12-16.md`](results/multihop/RUN_2026-12-16.md).

```bash
python benchmarks/fusion_study.py --datasets scifact,fiqa,nfcorpus
```

### Encoders

Dense retrieval alone, flat index, full test sets for SciFact and NFCorpus, 1,000 questions for
the multi-hop sets. Same runner type (4 CPU cores, no GPU); p95 includes encoding the query.

| nDCG@10 | params | SciFact | NFCorpus | HotpotQA | 2Wiki | MuSiQue | SciFact p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| [`bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (default) | 33M | 0.7127 | 0.3455 | 0.8590 | 0.7750 | 0.5554 | ~140–165 |
| [`bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5) | 110M | 0.7404 | 0.3756 | **0.8756** | 0.7745 | **0.5961** | ~150 |
| [`e5-base-v2`](https://huggingface.co/intfloat/e5-base-v2) | 110M | 0.7194 | 0.3560 | 0.8691 | **0.7765** | 0.5247 | ~167 |
| [`bge-large-en-v1.5`](https://huggingface.co/BAAI/bge-large-en-v1.5) | 335M | **0.7463** | **0.3838** | — | — | — | ~353 |
| [`e5-large-v2`](https://huggingface.co/intfloat/e5-large-v2) | 335M | 0.7222 | 0.3744 | — | — | — | ~410 |

`bge-base` is the best trade on CPU: +2.8 to +4.1 nDCG@10 points over the default on SciFact,
NFCorpus and MuSiQue at about the same query latency on this runner. `bge-large` adds under one
more point at more than twice the latency, and `e5-large` trails `bge-base` at almost three times. Equal-weight RRF hybrid falls below dense alone on
HotpotQA and 2Wiki with every encoder, and on all five sets with `bge-base`, which is why the
service now uses [weighted fusion](#fusion-weights). Choose an encoder with
`--model` in the benchmarks or `NEURALSEARCH_MODEL` in the service.

### Reranking cost on CPU

Same 50 hybrid candidates per query, first 100 SciFact test queries, one 4-core runner, no GPU.
Latency is the reranking step alone ([run notes](results/scifact/RUN_2026-12-16.md#reranking-cost-on-cpu)).

| Reranker | nDCG@10 | mean per query |
|---|---:|---:|
| MiniLM-L6 (default) | 0.7232 | 4.3 s |
| `bge-reranker-base`, fp32 | 0.7469 | 27.5 s |
| `bge-reranker-base`, int8 | **0.7590** | 11.2 s |
| `bge-reranker-base`, int8, 256 tokens | 0.6975 | 4.9 s |
| MiniLM over 50, then int8 `bge-reranker-base` over 20 | 0.7481 | 8.9 s |

Int8 makes the strong reranker about 2.45 times faster with no measured loss; turn it on with
`NEURALSEARCH_RERANK_INT8=on` (service) or `--rerank-int8` (benchmarks). Shorter inputs cost
5 points on SciFact's long abstracts. Even with int8, cross-encoder reranking on four CPU cores
takes seconds per query, so it stays off by default and is meant for batch work or a GPU.

### Answers on the multi-hop sets

A free extractive reader ([`deepset/roberta-base-squad2`](https://huggingface.co/deepset/roberta-base-squad2),
125M, CPU) reads each system's top five passages ([`benchmarks/reader_eval.py`](benchmarks/reader_eval.py)).

| F1 (%) | HotpotQA | 2Wiki | MuSiQue |
|---|---:|---:|---:|
| BM25 | 35.0 | 13.8 | 18.0 |
| hybrid | 38.5 | 12.9 | 20.9 |
| graph + query entities | 39.0 | 13.0 | 20.9 |
| BM25 + Llama-3.3-70B, published | 63.4 | 51.2 | 28.8 |

Hybrid beats BM25 on HotpotQA and MuSiQue (Holm p < 0.01); no graph variant differs from hybrid.
The reader is the bottleneck: a 70B generative reader on BM25 passages scores 11 to 37 points
more, and 2Wiki's comparison questions need answers that are not spans. Details:
[`results/multihop/RUN_2026-12-16.md`](results/multihop/RUN_2026-12-16.md).

### Answers: citation precision on SciFact

300 queries, hybrid mode. BEIR has relevance judgments, not reference answers, so
the answer layer is scored on the one question the judgments can settle: **are
the documents it cites the documents the judges marked relevant?**

| Metric | Value |
|---|---:|
| answered / refused | 264 / 36 (12 % refused for low coverage) |
| mean citation precision | 0.625 |
| queries with a relevant doc in the evidence | 0.730 |
| mean query-term coverage | 0.698 |
| latency p50 / p95 | 121 ms / 163 ms |

73 % of queries put at least one judged-relevant passage into the numbered
evidence, so the rest is a retrieval gap, not a writing gap. Of the answers,
62.5 % of cited passages are judged relevant, with a 95 % bootstrap interval of
0.566–0.684 at n = 300; counted over all 300 questions with a refusal as zero,
the figure is 0.550. The earlier writer spread its sentences over the top three
passages by query-term overlap and scored 0.495; a paired bootstrap on the same
questions puts the gain from staying inside the passage the retriever ranked
first at +0.114 (95 % CI +0.082 to +0.148, 83 wins, 21 losses).

Refusals are not evenly caused: 17 of the 36 had a judged-relevant passage in the
evidence and were rejected by the coverage check alone, 11 lost it in the
evidence window, 8 never retrieved one. Definitions, the dev/test split and the
word-form limitation are in [`docs/EVALUATION.md`](docs/EVALUATION.md).
Faithfulness against reference answers is **not** measured: there is no
reference answer set. Every answer does carry a reference-free support score,
the share of each sentence's words found in the passages it cites
([`rag/guard.py`](src/neuralsearch/rag/guard.py)). Extractive answers score 1.0
by construction; the score matters for model-written answers, where it is a
guard (below).

**Stemming study.** The word-form gap was tested directly
([`evaluate_stemming.py`](benchmarks/evaluate_stemming.py),
[`coverage_stemming.json`](results/scifact/coverage_stemming.json)): matching
coverage on Snowball stems would answer 16 of the 36 refusals, but those newly
answered queries average 0.3125 citation precision and answered precision falls
from 0.625 to 0.606. More answers at lower precision fails the rule set for the
change, so the whole-word matcher and the 0.5 threshold stay.

<details>
<summary>Reproduce</summary>

```bash
python benchmarks/evaluate_answers.py --dataset scifact --queries 300 --mode hybrid
python benchmarks/analyse_answers.py --dataset scifact --queries 300 --mode hybrid
python benchmarks/evaluate_stemming.py --dataset scifact --queries 300
```

</details>

### ShopAssist AI: replacing ChromaDB

[`integrations/shopassist/`](integrations/shopassist) holds a Chroma-shaped
adapter (`query(query_texts, n_results, where)`) and the before/after
measurement. The catalogue is a generated 240-product sample, and the queries
are derived from the products the way a shopper would phrase them. The public
ShopAssist AI repository cannot stand in for it: its mock catalogue holds 3
products and a short FAQ, and the Chroma store it commits is empty (checked on
2026-12-16), which is too little to rank. `chromadb` is not installed, so the
baseline is the documented equivalent of Chroma's default:
[`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
plus HNSW cosine at the default `ef`
([`integration.json`](results/shopassist/integration.json)).

| Config | nDCG@10 | MRR@10 | p95 (ms) |
|---|---:|---:|---:|
| chroma-default-equivalent | 0.3743 | 0.5554 | 389 |
| neuralsearch-bm25 | 0.4039 | 0.6654 | 3.4 |
| neuralsearch-dense | 0.3875 | 0.5713 | 653 |
| neuralsearch-hybrid | 0.3878 | 0.5829 | 750 |
| neuralsearch-hybrid-rerank | **0.4061** | 0.5989 | 2367 |

The best replacement gains **+0.032 nDCG@10 (+8.5 % relative) and +0.04 MRR
over the Chroma default**, and plain BM25 already gets 0.4039 at 3.4 ms. On a
small, keyword-heavy catalogue the lexical index is hard to beat, and the dense
and hybrid modes are slower on CPU because query encoding dominates.

### Recall vs QPS

<p align="center">
  <img src="results/recall_qps.png" alt="Recall@10 against queries per second for each HNSW backend" width="75%">
</p>

SciFact vectors (5,183), 60 queries, exact flat search as truth, `M=32`,
`efConstruction=200`, `efSearch` swept
([`hnsw_sweep.json`](results/scifact/hnsw_sweep.json)). Cells are recall@10 /
queries per second.

| Backend | ef=10 | ef=40 | ef=80 | ef=160 | Build (s) |
|---|---:|---:|---:|---:|---:|
| own HNSW (C++, AVX2) | 0.9650 / 5259 | 0.9967 / 2215 | **1.0000 / 1600** | 1.0000 / 1074 | 1.1 |
| own HNSW (Python) | 0.9667 / 292 | 0.9983 / 125 | 1.0000 / 89 | 1.0000 / 55 | 261.0 |
| hnswlib | 0.9100 / 4254 | 0.9850 / 2368 | 0.9967 / 1522 | 1.0000 / 1189 | 0.7 |
| FAISS HNSW | 0.9117 / 4304 | 0.9883 / 2183 | 0.9983 / 1731 | 1.0000 / 957 | 1.1 |

The same graph, two constants. The Python core is a faithful reference and 18x
slower per query than the compiled one at `ef=80` (89 vs 1600 qps). The C++ core
(same algorithm, same seed) sits next to hnswlib on speed (1600 vs 1522 qps at
`ef=80`) with higher recall, and reaches recall 1.0 at `ef=80` while hnswlib
needs `ef=160`.

The build is parallel: each insert batch runs on all hardware threads by default
(`threads = 0`) with 512 node-lock stripes, and is sorted by level, highest
first, so the parallel graph keeps the recall of the sequential one;
`threads = 1` reproduces the sequential graph exactly. The profile behind it (76 %
of the build in distance evaluations) is in
[`docs/PROGRESS.md`](docs/PROGRESS.md), sections T3 and T3b.

> [!IMPORTANT]
> The index is small (5,183 vectors), so the Python-side call overhead inside
> hnswlib's `knn_query` is a large share of its time, and these numbers come from
> one process on one laptop. Query rates move by up to 2x between runs on the
> same code, so compare rows within a run, not across runs.

## Answers with citations

[`src/neuralsearch/rag/`](src/neuralsearch/rag) turns ranked passages into an
answer that can be checked:

1. **Evidence.** Every passage is numbered with its `doc_id`, rank and score.
   Near-duplicates are dropped (token Jaccard overlap ≥ 0.85), and the evidence
   stops at 6 passages or 6,000 characters.
2. **Coverage gate.** Coverage is the share of query content terms that appear in
   the evidence. Below 50 % the answer is "no supporting evidence found", not a
   top-1 guess, and the response says why.
3. **Extractive writer (default).** It stays inside the passage the retriever
   ranked first: up to three of its sentences that share content terms with the
   query, in the passage's own order, each with its `[n]` marker. Only if that
   passage shares no term with the query does it fall back to the best sentences
   elsewhere in the evidence. Deterministic, no model, no network.
4. **Optional local LLM.** `NEURALSEARCH_LLM=ollama` switches to a local model
   ([`llama3.2`](https://ollama.com/library/llama3.2) by default). The prompt
   allows only the numbered passages, markers that point at a passage we did not
   send are stripped, and an answer with no valid marker falls back to the
   extractive one.
5. **Prompt-injection guard.** Anyone who can add a document can write text
   aimed at the model. Passages reach it inside `<passage id="n">` tags that the
   text cannot close, under a system message that says passage text is quoted
   data. A passage that addresses a model ("ignore previous instructions", "you
   are now", fake tags) is withheld from it and named in `notes`, and a model
   answer that is less than `NEURALSEARCH_MIN_FAITHFULNESS` (60 %) backed by its
   cited passages is replaced by the extractive answer. The checks are lexical:
   they stop a model from following a planted instruction or inventing facts,
   not a reversal of meaning in the passage's own words.

```bash
curl -s -X POST http://127.0.0.1:8000/answer \
  -H 'Content-Type: application/json' \
  -d '{"query": "does aspirin reduce the risk of heart attack", "mode": "hybrid"}'
```

## Quickstart

**1. Install**

```bash
git clone https://github.com/Rameshwor34/neuralsearch-graphrag
cd neuralsearch-graphrag
python scripts/dev.py install      # .venv with the dev,dense,rerank,graph,api,ingest extras
```

The same command works in bash, zsh, PowerShell and cmd. Pick other extras with
`--extras api,test`, or a CUDA PyTorch build with
`--torch-index https://download.pytorch.org/whl/cu128`.

**2. Compile the C++ HNSW core (optional).** Needs CMake and a C++17 compiler.
Without it the stack falls back to the pure-Python HNSW
(`get_hnsw_class("auto")` in [`hnsw/selector.py`](src/neuralsearch/hnsw/selector.py)).

```bash
python scripts/build_cpp.py
```

**3. Benchmark.** One command downloads the data, builds the indexes and writes
`results/TABLES.md` and the plots.

```bash
python benchmarks/run_benchmark.py --all
```

**4. Serve** the API and demo UI on <http://127.0.0.1:8000>.

```bash
python -m uvicorn neuralsearch.api.main:app --host 127.0.0.1 --port 8000
```

[`scripts/dev.py`](scripts/dev.py) runs every step the same way on Linux,
macOS and Windows: `install`, `check` (what CI runs), `test`, `benchmark`,
`api`, `cpp` and `clean`, each using `.venv` when it exists. The
[`Makefile`](Makefile) is a thin wrapper over it (`make install`, `make check`, …).

### Install extras

The core package needs only numpy, scipy, requests and tqdm. Everything heavy is
an extra, so you install only what a mode needs:

| Extra | Pulls in | Needed for |
|---|---|---|
| `dense` | torch, sentence-transformers, faiss-cpu, hnswlib | dense retrieval and the ANN comparison |
| `rerank` | sentence-transformers, torch | the cross-encoder mode |
| `graph` | networkx, spaCy | GraphRAG, communities, routing |
| `splade` | torch, transformers | learned sparse retrieval |
| `api` | FastAPI, uvicorn, httpx, python-multipart | the service and demo UI |
| `ingest` | pypdf | PDF files in a customer corpus |
| `ui` | Playwright | browser tests of the demo page |
| `dev` | pytest, hypothesis, ruff, mypy, rank_bm25, snowballstemmer, matplotlib, pandas, beir | tests, lint and benchmark reports |

### Docker

```bash
docker compose up --build
```

This serves the API on port 8000 with data, cache and models in named volumes, so
downloads and embeddings survive restarts. The image is a two-stage build with
CPU-only PyTorch and the C++ HNSW core compiled in, and it runs as a non-root user
(uid 1000). See [`docker-compose.yml`](docker-compose.yml),
[`docker/Dockerfile`](docker/Dockerfile) and [`docs/DEPLOY.md`](docs/DEPLOY.md).

### Your own documents

Point `NEURALSEARCH_CORPUS` at a folder or a file and the service searches that
instead of a benchmark. It reads `.txt`, `.md` and `.pdf` files (folders are read
recursively), plus `.jsonl` and `.csv` exports with a `text`, `content` or `body`
field and an optional `id` and `title`. Long documents are split into
overlapping passages of 300 words, with ids like `manual.pdf#3`.

```bash
neuralsearch-corpus ./my-docs          # check what will be indexed
NEURALSEARCH_CORPUS=./my-docs uvicorn neuralsearch.api.main:app --port 8000
```

The corpus name carries a fingerprint of its content, so embeddings and the
graph are rebuilt whenever a document changes. In Docker, mount the folder and
uncomment `NEURALSEARCH_CORPUS` in [`docker-compose.yml`](docker-compose.yml).

### Adding and removing documents while it runs

The API takes changes without a restart. A new or replaced document is
searchable in every mode as soon as the call returns: BM25 updates only the
postings of the words in the changed passages, the new passages are encoded
once and appended to the vector index, and the entity graph extracts only the
new passages while recomputing document frequencies and edge weights from cached
per-passage counts. Deleted passages are skipped at once and dropped from the
vector index when they pass a fifth of it. On a synthetic 50,000-document
corpus (5.5 million postings, 4-core Xeon) one BM25 add takes 2.2 ms and one
removal 6.1 ms, where a rebuild takes 5.2 s; on SciFact an incremental graph
add, remove or replace takes 0.20–0.29 s against a 4.38 s cold rebuild and
matches a cold build on every edge weight (delta 0.0) and all 300 graph
rankings ([`graph_incremental.json`](results/scifact/graph_incremental.json)). Scores
after any series of changes equal a fresh build over the same documents, and
tests check this after random changes.

```bash
curl -X POST localhost:8000/documents -H "X-API-Key: $ADMIN_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"documents": [{"id": "kettle-warranty", "title": "Kettle warranty",
       "text": "Every kettle has a two year warranty.", "metadata": {"lang": "en"}}]}'
curl localhost:8000/documents/kettle-warranty -H "X-API-Key: $KEY"
curl -X DELETE localhost:8000/documents/kettle-warranty -H "X-API-Key: $ADMIN_KEY"
```

Posting an id that exists replaces it. Long texts are split into passages
(`kettle-warranty#0`, `#1`, ...) and deleted together. Up to 256 documents go
in one call. Changes are written to an append-only log with the new vectors next
to it (`<cache>/store/<corpus>/`, or `NEURALSEARCH_STORE`), and replayed on the
next start without encoding again. Writes need a key: with
`NEURALSEARCH_ADMIN_KEYS` set only those keys may change documents, otherwise
any API key may; with no keys at all writes are refused unless
`NEURALSEARCH_OPEN_WRITES=1`.

### Several collections in one service

One process can serve several corpora, for example one per customer. Point
`NEURALSEARCH_COLLECTIONS` at a folder: each subfolder, and each `.jsonl`,
`.csv`, `.txt`, `.md` or `.pdf` file in it, becomes a collection named after it
(`acme/` gives `acme`, `Globex Corp.jsonl` gives `globex-corp`). The corpus from
`NEURALSEARCH_CORPUS` or `NEURALSEARCH_DATASET` is the `default` collection.

```bash
curl localhost:8000/collections -H "X-API-Key: $KEY"
curl -X POST localhost:8000/search -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"query": "kettle warranty", "collection": "acme"}'
```

Every search, answer and document call takes `collection` (in the body, or as
`?collection=` on `GET` and `DELETE`), and uses `default` when it is left out.
Each collection keeps its own indexes, document log and caches; the models are
loaded once and shared. Collections are built one after another at start-up,
the default first, and `/health/ready` turns 200 when all of them are ready.

To keep customers apart, list keys per collection in
`NEURALSEARCH_COLLECTION_KEYS_FILE`, one `<collection> <key>` pair per line.
Only those keys and the admin keys may use that collection, and any other key
gets 404, as if it did not exist. Collections the file does not name are open
to every key, and a key in the file works without also being in
`NEURALSEARCH_API_KEYS`.

## API

| Endpoint | Purpose |
|---|---|
| `POST /search` | `{query, mode, k, offset, filters, highlights}`; `mode` is one of `bm25, dense, hybrid, rerank, graph, router, splade` (`colbert` when `NEURALSEARCH_COLBERT=1`) |
| `POST /search/batch` | several searches served concurrently, capped by `NEURALSEARCH_MAX_CONCURRENCY` |
| `POST /answer` | retrieval plus an answer with `[n]` citations and a coverage score |
| `POST /answer/stream` | the same answer streamed as Server-Sent Events (metadata event, text chunks, `[DONE]`) |
| `POST /conversation/answer` | answer inside a stateful conversation session, with prior turns as context |
| `GET /conversation/{session_id}/history` | recent turns of a conversation session |
| `DELETE /conversation/{session_id}` | delete a conversation session |
| `POST /compare` | the same query through several modes at once (the demo UI uses this) |
| `GET /explain` | score and rank per mode for one document, plus the graph path |
| `GET /communities` | Louvain communities of the entity graph with summaries |
| `GET /modes` | the modes the service knows and the ones loaded right now |
| `GET /collections` | the collections this key may use, with build state, passage count and modes |
| `POST /documents` | add documents, or replace those whose id exists (needs a key that may write) |
| `GET /documents/{id}` | a document's passages and metadata |
| `DELETE /documents/{id}` | delete a document and all its passages (needs a key that may write) |
| `GET /health` | `ok`, `starting` or `failed`, uptime, counters, loaded modes, modes that failed to load and why, corpus name |
| `GET /health/live` | 200 while the process runs (liveness probe) |
| `GET /health/ready` | 200 once every index is built, 503 while starting or after a failed build (readiness probe) |
| `GET /metrics` | Prometheus text exposition: requests and latency histograms per route and per mode, errors per mode, which modes are up, build state |

Each search result has the passage id, its `document_id`, `title`, `score`,
text, `metadata` (the `source` file for folder corpora, and whatever metadata a
client sent with a document it added) and `highlights`: up to two snippets with
`[start, end]` spans for the query's words, so a client can mark them in its own
markup. `offset` pages through results (`next_offset` is `null` on the last
page; `offset + k` is at most 1000), and `filters` keeps results whose fields
match:

```json
{"query": "refund time", "mode": "hybrid", "k": 5,
 "filters": {"lang": "en", "source": ["policies/refunds.md", "faq.csv"]}}
```

Strings match without regard to case, a list means any of its values, and a
field a result does not have never matches. Filters apply to the top 1000
candidates of the ranking (`candidates` in the response says how many were
read). `router` runs graph expansion only when the top hybrid scores nearly tie
(see [Query routing](#query-routing)); `splade` loads only with
`NEURALSEARCH_SPLADE=1`.

Under load the service batches query encoding (concurrent requests share one
encoder call; a lone request is not delayed), runs the BM25 and dense halves of
a hybrid search side by side, and answers repeated searches from an in-memory
cache (`"cached": true` in the response). Any document change clears the cache.

Every response carries an `X-Request-ID` header (the caller's own, when it is a
safe token, or a new one), and every log line written for that request
carries the same id, so a support ticket can quote it. Each mode loads on its
own: a mode listed in `NEURALSEARCH_REQUIRED_MODES` that fails stops the start
with the reason in `/health/ready`, and any other mode that fails is switched
off, logged as an error and shown in `/health` and as
`neuralsearch_mode_up{mode="..."} 0`.

Configuration is by environment variable. Every one is listed, with its
default, in [`.env.example`](.env.example); copy it to `.env` and
`docker compose` picks it up. `python -m neuralsearch.settings` prints the
values the service will use (keys hidden) and exits 1 naming every bad value;
the service runs the same check before it loads anything, and warns about
`NEURALSEARCH_*` names it does not read (usually a typo).


| Variable | Default | Meaning |
|---|---|---|
| `NEURALSEARCH_CORPUS` | empty | folder or file of your own documents; overrides `NEURALSEARCH_DATASET` |
| `NEURALSEARCH_CORPUS_NAME` | folder or file name | label for the corpus in `/health` and cache names |
| `NEURALSEARCH_COLLECTIONS` | empty | folder whose subfolders and files are served as extra named collections (see [Several collections](#several-collections-in-one-service)) |
| `NEURALSEARCH_CHUNK_WORDS` / `NEURALSEARCH_CHUNK_OVERLAP` | `300` / `50` | passage size and overlap for long documents |
| `NEURALSEARCH_DATASET` | `scifact` | BEIR dataset to load when no corpus is set |
| `NEURALSEARCH_MODEL` | `bge-small-en-v1.5` | dense encoder; `multilingual-e5-small` for documents that are not in English |
| `NEURALSEARCH_MODEL_REVISION` | pinned commit | Hugging Face commit, tag or branch for that encoder; the embedding cache is rebuilt when it changes |
| `NEURALSEARCH_RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | cross-encoder for `rerank` mode; `BAAI/bge-reranker-base` ranks SciFact better but takes about 20 s per query on 4 CPU cores, so use it with a GPU |
| `NEURALSEARCH_RERANK_INT8` | `off` | `on` swaps the reranker's linear layers for int8 on CPU; with `bge-reranker-base` it cut SciFact reranking from 27.5 s to 11.2 s per query with no loss in nDCG@10 (see [Reranking cost on CPU](#reranking-cost-on-cpu)) |
| `NEURALSEARCH_DEVICE` | `auto` | `cpu`, `cuda` or `auto` |
| `NEURALSEARCH_TOKENIZER` | `unicode` | words for BM25 and highlights: `unicode` reads every script (accents and case folded, Chinese and Japanese in character pairs); `ascii` keeps only `a-z` and `0-9` |
| `NEURALSEARCH_DENSE_INDEX` | `auto` | `auto` searches exactly below 50k passages and uses the C++ HNSW above; or force `flat`, `own-hnsw`, `hnswlib`, `faiss-flat`, `faiss-hnsw` |
| `NEURALSEARCH_HYBRID_FUSION` | `weighted` | how `hybrid` merges BM25 and dense: `weighted` (min-max score fusion) or `rrf` (reciprocal rank fusion); see [Fusion](#fusion-weights) |
| `NEURALSEARCH_HYBRID_DENSE_WEIGHT` | `0.7` | dense share of the fusion, from 0 (BM25 only) to 1 (dense only); cross-validation picked 0.6 to 0.8 on all six benchmark sets |
| `NEURALSEARCH_HNSW_M` / `NEURALSEARCH_HNSW_EF_CONSTRUCTION` / `NEURALSEARCH_HNSW_EF` | `32` / `200` / `80` | HNSW graph degree, build effort and search effort (`ef=80` gave recall 1.0 on SciFact) |
| `NEURALSEARCH_SPLADE` | off | `1` adds the `splade` mode (needs torch, downloads a 440 MB model, covers the start-up corpus only) |
| `NEURALSEARCH_COLBERT` | off | `1` adds the `colbert` late-interaction mode (MaxSim over token embeddings; needs sentence-transformers, downloads the encoder model) |
| `NEURALSEARCH_QUERY_BATCH` | `32` | most queries encoded together when requests arrive at once; `1` turns batching off |
| `NEURALSEARCH_RESULT_CACHE_SIZE` / `NEURALSEARCH_RESULT_CACHE_TTL_S` | `1024` / `300` | searches kept in memory per process and for how long (`0` turns it off); any document change clears it |
| `NEURALSEARCH_LLM` | empty (extractive) | `ollama` for local LLM prose |
| `NEURALSEARCH_ANSWER_MATCH` | `exact` | how `/answer` compares question and evidence words: `stem` also matches other forms ("reduces" for "reduce"), which answers more questions at lower citation precision on SciFact |
| `NEURALSEARCH_MIN_FAITHFULNESS` | `0.6` | share of a model answer's words that its cited passages must contain; below it the extractive answer is used |
| `NEURALSEARCH_OLLAMA_HOST` | `OLLAMA_HOST`, else `http://127.0.0.1:11434` | Ollama server; in Docker use `http://host.docker.internal:11434` or the service name |
| `NEURALSEARCH_OLLAMA_MODEL` / `NEURALSEARCH_OLLAMA_TIMEOUT_S` | `llama3.2` / `60` | Ollama model for answers and community summaries, and seconds to wait for one |
| `NEURALSEARCH_API_KEYS` / `NEURALSEARCH_API_KEYS_FILE` | empty (open) | comma-separated keys, or a file with one per line; when set, every route but `/` and the `/health` probes needs `X-API-Key` or `Authorization: Bearer` |
| `NEURALSEARCH_ADMIN_KEYS` / `NEURALSEARCH_ADMIN_KEYS_FILE` | empty | keys that may change documents (they can read too); when set, other keys can only read |
| `NEURALSEARCH_COLLECTION_KEYS_FILE` | empty | lines of `<collection> <key>`: only those keys and admin keys may use that collection |
| `NEURALSEARCH_OPEN_WRITES` | empty | `1` allows document changes with no keys at all (local use only) |
| `NEURALSEARCH_WRITE_TIMEOUT_S` | `300` | seconds a document change may take before it answers 504 |
| `NEURALSEARCH_STORE` | `<cache>/store` | where document changes are kept; `off` keeps them in memory only |
| `NEURALSEARCH_DOCUMENT_API` | `on` | `off` serves a fixed corpus with no document changes |
| `NEURALSEARCH_RATE_LIMIT` | empty (off) | for example `60/minute`, per key (or per client address without keys); over it the API answers 429 with `Retry-After` |
| `NEURALSEARCH_CORS_ORIGINS` | empty (same origin) | comma-separated browser origins allowed to call the API |
| `NEURALSEARCH_MAX_CONCURRENCY` | `4` | search, answer and explain calls allowed to run at once; the rest wait |
| `NEURALSEARCH_REQUEST_TIMEOUT_S` | `30` | seconds before a call answers 504 (or 503 if it never got a slot) |
| `NEURALSEARCH_METRICS_PUBLIC` | empty | `1` leaves `/metrics` open when keys are on |
| `NEURALSEARCH_REQUIRED_MODES` | `bm25,dense,hybrid` | modes the service refuses to start without; `none` starts with whatever loads |
| `NEURALSEARCH_LOG_FORMAT` | `text` (`json` in Docker) | `json` writes one JSON object per log line, with the request id |
| `NEURALSEARCH_LOG_LEVEL` | `INFO` | `DEBUG` also logs health probes and metric scrapes |
| `NEURALSEARCH_TRACING` | empty | `1` turns on W3C trace-context: every request gets a trace id, echoes it in the response `traceparent` header and puts it on each log line, so calls can be followed across services |
| `NEURALSEARCH_CONVERSATION_MAX_TURNS` | `5` | how many previous turns a conversation session keeps as context for follow-up questions |
| `NEURALSEARCH_CONVERSATION_TTL_S` | `600` | seconds of inactivity after which a conversation session expires |
| `NEURALSEARCH_LAZY_START` | empty | `1` builds the indices on the first request instead of at start-up |
| `NEURALSEARCH_DATA` / `NEURALSEARCH_CACHE` | `data/` / `cache/` | where datasets and embeddings are kept |

## Tests and CI

```bash
python scripts/dev.py install --extras api,ingest,test
python scripts/dev.py cpp                 # optional C++ core
python scripts/dev.py check --coverage    # lint, format, mypy, suite and coverage gate
```

[CI](.github/workflows/ci.yml) runs four jobs on every push and pull request to
`main`:

| Job | What it checks |
|---|---|
| `test` (Python 3.10 and 3.12) | installs `.[api,ingest,test]`, lint, format, mypy, builds the C++ core and fails if it does not import, then the suite with a **coverage gate** (`fail_under` in [`pyproject.toml`](pyproject.toml), 86 % measured), and that the wheel ships the demo UI |
| `portable` (Windows and macOS) | the same install, C++ build and checks through [`scripts/dev.py`](scripts/dev.py), so the developer scripts keep working off Linux |
| `ui` | the Playwright browser tests of the demo page in Chromium; the job fails if any of them skips |
| `docker` | builds the image, then end-to-end checks against a running container: customer corpus, run-time documents, observability, filters and highlights, Nepali and Chinese keyword search, a **load test** ([`load_test.py`](benchmarks/load_test.py): 400 BM25 searches at 16 at a time and 200 hybrid searches at 8, no failures allowed, p95 under 1 s and 3 s) and pinned model revisions |

No model, GPU or dataset download is needed outside the Docker job. In the
`test` job the suite collects 468 tests: **463 pass and 5 skip**. The skips guard
optional parts that job does not install:

| Skipped | Count | Missing |
|---|---:|---|
| report plot tests | 2 | matplotlib |
| spaCy extractor test | 1 | spaCy |
| SPLADE pooling test | 1 | torch |
| Playwright UI module | 1 | Playwright (run in the `ui` job) |

With the `dev`, `graph`, `splade` and `ui` extras installed they run too. What each test file covers is in
[`docs/TESTING.md`](docs/TESTING.md).

## Repository layout

| Path | Contents |
|---|---|
| [`src/neuralsearch/data/`](src/neuralsearch/data) | BEIR download, cache, checksum |
| [`src/neuralsearch/lexical/`](src/neuralsearch/lexical) | own BM25, its retriever adapter, optional SPLADE encoder and retriever |
| [`src/neuralsearch/dense/`](src/neuralsearch/dense) | encoder, vector index backends (flat, FAISS, hnswlib, own HNSW) |
| [`src/neuralsearch/hybrid/`](src/neuralsearch/hybrid) | RRF and weighted fusion, margin-based query router |
| [`src/neuralsearch/rerank/`](src/neuralsearch/rerank) | cross-encoder reranker |
| [`src/neuralsearch/hnsw/`](src/neuralsearch/hnsw) | pure-Python HNSW, backend selector (C++ when built) |
| [`src/neuralsearch/graph/`](src/neuralsearch/graph) | entities, bipartite graph, communities, PageRank retrieval |
| [`src/neuralsearch/rag/`](src/neuralsearch/rag) | evidence builder, cited answers, optional local LLM, citation-precision evaluation |
| [`src/neuralsearch/eval/`](src/neuralsearch/eval), [`bench/`](src/neuralsearch/bench) | metrics, latency statistics, benchmark pipeline |
| [`src/neuralsearch/api/`](src/neuralsearch/api) | FastAPI service and static demo UI |
| [`cpp/hnsw/`](cpp/hnsw) | C++ core (CMake + pybind11, AVX2 when available) and build profiler |
| [`benchmarks/`](benchmarks) | benchmark, answer, routing, SPLADE, stemming and extractor evaluations; report and plots |
| [`integrations/shopassist/`](integrations/shopassist) | Chroma-shaped adapter and before/after evaluation |
| [`scripts/`](scripts) | C++ build, HNSW profiling, sweep, UI capture, environment setup |
| [`results/`](results) | JSON record of every run, `TABLES.md`, the recall/QPS plot |
| [`tests/`](tests) | unit, property, parity, API and browser tests |
| [`docs/`](docs) | math notes, architecture, testing, evaluation, progress log, roadmap, deployment, write-up |

## Reproducibility

- Seeds are fixed in `neuralsearch.config.set_seed`; HNSW level sampling is
  seeded per index.
- Every result record carries `git_sha`, `git_dirty`, seed, hardware and the
  command. [`results/TABLES.md`](results/TABLES.md) is regenerated from those
  records by [`benchmarks/report.py`](benchmarks/report.py).
- Datasets and embeddings are cached under `data/` and `cache/` (gitignored) and
  rebuilt by scripts; indexes never enter git.
- The [Benchmark workflow](.github/workflows/benchmark.yml) reruns any dataset
  on a GitHub-hosted CPU runner (Actions tab → Benchmark → Run workflow) and
  uploads the records, so a number in this README can be checked without local
  hardware.
- Non-determinism is limited to GPU kernels and hnswlib/FAISS internal threading;
  this is recorded rather than hidden.

## Milestones

| | Milestone | Outcome |
|:---:|---|---|
| ✅ | **M1** BM25 (own) and dense baselines on SciFact and FiQA | both complete; FiQA dense, hybrid and rerank measured on a GitHub runner on 2026-12-16 |
| ✅ | **M2** Hybrid RRF and cross-encoder rerank, ablation table | measured; the default MiniLM reranker loses nDCG on SciFact and FiQA, `bge-reranker-base` gains on SciFact but is too slow for CPU serving |
| ✅ | **M3** Own HNSW (Python, then C++) vs hnswlib | the C++ core is faster than hnswlib at equal recall |
| ✅ | **M4** GraphRAG: entities, communities, multi-hop on HotpotQA | small gains at depth, reported as measured |
| ✅ | **M5** FastAPI service, demo UI, write-up | [`docs/WRITEUP.md`](docs/WRITEUP.md) |
| ✅ | **M6** Cited-answer layer (`/answer`, `/communities`) | coverage-based refusal and citation validation |
| ✅ | **M7** Answer-level evaluation | citation precision 0.625; reference-free support score per answer; reference faithfulness not measured |

After v1.0 (2026-12-13 to 2026-12-15), each change was measured before it was
kept:

| | Change | Outcome |
|:---:|---|---|
| ✅ | Parallel C++ HNSW build | 11.7 s → 1.02 s (hnswlib 0.65 s), recall kept by level-ordered inserts |
| ✅ | Entity extractor selection (`--graph-extractor`) | `en_core_web_sm` measured; the blank extractor stays the default |
| ➖ | Query-type routing | ahead on two small sets; on the 1,000-question sets no router beats always-hybrid (see [Query routing](#query-routing)) |
| ✅ | HippoRAG 2 multi-hop sets | 3 × 1,000 questions with full corpora; BM25 within 3.6 points of the published numbers |
| ✅ | Title links in the graph | 2Wiki Recall@100 82.1 → 98.0 with no model; top-5 unchanged without a reranker, +1.0 nDCG@10 with one (2Wiki, p 0.0006) and +0.2 on MuSiQue (p 0.0034) |
| ✅ | Answer EM / F1 on multi-hop | free extractive reader; hybrid beats BM25 on two of three sets, the graph ties (see [Answers on the multi-hop sets](#answers-on-the-multi-hop-sets)) |
| ✅ | Int8 reranker | `bge-reranker-base` 27.5 s → 11.2 s per query on CPU, nDCG@10 kept (see [Reranking cost on CPU](#reranking-cost-on-cpu)) |
| ✅ | More encoders | `bge-base`, `bge-large`, `e5-base`, `e5-large` measured on up to five sets (see [Encoders](#encoders)) |
| ✅ | Weighted fusion | cross-validated dense weight 0.6–0.8 on six sets; FiQA 0.3504 → 0.4139 (dense 0.4035); now the served default (see [Fusion weights](#fusion-weights)) |
| ✅ | Significance tests | paired bootstrap and randomisation tests, Holm-corrected, in every report table |
| ✅ | SPLADE learned sparse retrieval | best point estimate on SciFact as an RRF member |
| ➖ | Snowball stemming for coverage | measured and **not shipped**: it lowers citation precision |
| ✅ | Incremental graph weight parity | cached per-passage entity counts recompute `df` and edge weights on add/remove/replace; 300/300 SciFact rankings match a cold rebuild (weight delta 0.0) |

## Roadmap

What is still open and what blocks it. Details are in
[`docs/DEVELOPMENT_ROADMAP.md`](docs/DEVELOPMENT_ROADMAP.md).

| Item | Status | What it needs |
|---|---|---|
| Incremental ingestion | done | the documents API adds, replaces and deletes at run time; BM25, vectors and the graph change in place and changes survive restarts. Graph updates recompute weights from cached per-passage counts and match a cold rebuild on all 300 SciFact rankings (edge-weight delta 0.0) |
| Answer faithfulness | harness built, not measured | `eval/qa_dataset.py` builds reference spans from BEIR; `eval/llm_judge.py` scores correctness and refusals; a fixed-judge run is still needed |
| Graph on FiQA | measured, not worth it yet | a faster or better extractor (`en_core_web_sm` would take about 1.9 hours for +0.001 nDCG) |
| HNSW thread sweep | open | a synthetic rerun on an idle machine; real SciFact vectors already favour all 20 threads |
| Late interaction and a larger corpus | retriever implemented, fusion pending | `dense/colbert.py` adds token-level MaxSim retrieval with a disk cache; a fusion measurement is still open |

## Documentation

| Document | What it covers |
|---|---|
| [`docs/WRITEUP.md`](docs/WRITEUP.md) | the 1,500-word technical write-up |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | modules, the retriever protocol, the data flow for one query |
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | answer metrics, the dev/test split, refusal causes, the stemming study |
| [`docs/PROGRESS.md`](docs/PROGRESS.md) | milestone log and the HNSW build profiling (T3, T3b) |
| [`docs/DEVELOPMENT_ROADMAP.md`](docs/DEVELOPMENT_ROADMAP.md) | what is left, why, and the measurement that settles each item |
| [`docs/TESTING.md`](docs/TESTING.md) | commands and what each test file covers |
| [`docs/DEPLOY.md`](docs/DEPLOY.md) | Docker and hosted deployment options |
| [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) | the machine and toolchain the numbers were measured on |
| [`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md) | decisions taken along the way and when to revisit them |
| [`docs/math/`](docs/math) | BM25, RRF, HNSW and GraphRAG notes |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | setting up, the checks a pull request must pass, reporting bugs |
| [`SECURITY.md`](SECURITY.md) | reporting a vulnerability privately, and what the service protects |

## Licence

NeuralSearch GraphRAG is source-available under the
[Business Source License 1.1](LICENSE).

| You want to | Allowed without asking? |
|---|---|
| read, copy, change and run it for learning, research or testing | yes |
| use it in production inside your own organisation | yes |
| use it in a free personal, research or teaching project | yes |
| sell it, host it for paying customers, embed it in a paid product or sell support for it | no, ask for a commercial licence |

Each version becomes [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)
four years after it is published. For a commercial licence, contact
[Rameshwor Poudel](https://github.com/Rameshwor34). Copies of the code taken
before the switch on 2026-12-16 stay under the MIT License they came with.

## Third-party models and data

The code is under the licence in [`LICENSE`](LICENSE). The models it downloads
and the datasets it benchmarks on are not part of the repository and keep
their own licences, which can be stricter. Check each one before you ship it in
a paid product.

| Used for | Name |
|---|---|
| dense retrieval (default) | [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| reranking (default) | [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) |
| reranking (optional) | [`BAAI/bge-reranker-base`](https://huggingface.co/BAAI/bge-reranker-base) |
| learned sparse retrieval | [`naver/splade-cocondenser-ensembledistil`](https://huggingface.co/naver/splade-cocondenser-ensembledistil) |
| other dense options | [`BAAI/bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5), [`BAAI/bge-large-en-v1.5`](https://huggingface.co/BAAI/bge-large-en-v1.5), [`intfloat/e5-small-v2`](https://huggingface.co/intfloat/e5-small-v2), [`intfloat/e5-base-v2`](https://huggingface.co/intfloat/e5-base-v2), [`intfloat/e5-large-v2`](https://huggingface.co/intfloat/e5-large-v2), [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) |
| answer extraction (benchmarks) | [`deepset/roberta-base-squad2`](https://huggingface.co/deepset/roberta-base-squad2) |
| multi-hop sets | HotpotQA, 2WikiMultihopQA and MuSiQue as released with [HippoRAG 2](https://huggingface.co/datasets/osunlp/HippoRAG_2) |
| entity extraction (optional) | spaCy [`en_core_web_sm`](https://spacy.io/models/en#en_core_web_sm) |
| benchmarks | SciFact, FiQA, NFCorpus and HotpotQA through [BEIR](https://github.com/beir-cellar/beir) |

Your own documents, served through `NEURALSEARCH_CORPUS` or
`NEURALSEARCH_COLLECTIONS`, need none of the benchmark datasets.

## References

- Robertson, Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.*
  Foundations and Trends in IR, 2009. [doi:10.1561/1500000019](https://doi.org/10.1561/1500000019)
- Cormack, Clarke, Buettcher. *Reciprocal Rank Fusion outperforms Condorcet and
  individual rank learning methods.* SIGIR 2009. [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114)
- Malkov, Yashunin. *Efficient and robust approximate nearest neighbor search
  using Hierarchical Navigable Small World graphs.* [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)
- Formal et al. *SPLADE v2: Sparse Lexical and Expansion Model for Information
  Retrieval.* [arXiv:2109.10086](https://arxiv.org/abs/2109.10086)
- Blondel et al. *Fast unfolding of communities in large networks* (Louvain).
  [arXiv:0803.0476](https://arxiv.org/abs/0803.0476)
- Edge et al. *From Local to Global: A Graph RAG Approach to Query-Focused
  Summarization.* [arXiv:2404.16130](https://arxiv.org/abs/2404.16130)
- Thakur et al. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of
  Information Retrieval Models.* [arXiv:2104.08663](https://arxiv.org/abs/2104.08663) ·
  [beir-cellar/beir](https://github.com/beir-cellar/beir)
- Libraries: [hnswlib](https://github.com/nmslib/hnswlib),
  [FAISS](https://github.com/facebookresearch/faiss),
  [sentence-transformers](https://www.sbert.net/),
  [pybind11](https://github.com/pybind/pybind11),
  [networkx](https://networkx.org/), [spaCy](https://spacy.io/),
  [FastAPI](https://fastapi.tiangolo.com/)

---

<div align="center">

Built by [Rameshwor Poudel](https://github.com/Rameshwor34) · source-available under the [Business Source License 1.1](LICENSE)

</div>
