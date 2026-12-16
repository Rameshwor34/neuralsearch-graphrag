# Research plan: when is graph retrieval worth its cost?

This file states what a paper built on this repository can honestly claim, how
the claim is tested, and what is still missing. It is kept next to the code so
that every number in a draft can be traced to a script and a run.

## Working title

**When is graph retrieval worth its cost? Cheap post-retrieval signals for
budget-aware routing in multi-hop RAG.**

## What is already known (related work)

Routing between plain and graph retrieval is an active topic. The claim below is
positioned against these papers; none of it should be described as "the first
router".

| Work | What it routes | Router | Needs an LLM to route? |
|---|---|---|---|
| Adaptive-RAG (Jeong et al., NAACL 2024) | no retrieval / single-step / multi-step | small classifier on the query | no (labels come from LLM runs) |
| QA-GraphRAG (Sheng et al., PVLDB 19, [paper](https://www.vldb.org/pvldb/vol19/p2224-sheng.pdf)) | start level inside a graph index (level 0 ≈ vector RAG) | 3-layer MLP on the query embedding | no |
| Use Graph When It Needs ([arXiv 2602.03578](https://arxiv.org/abs/2602.03578)) | dense RAG, graph RAG, or fused | scorer over syntactic query features | no |
| RAGRouter-Bench ([arXiv 2602.00296](https://arxiv.org/html/2602.00296)) | LLM-only, naive, graph, hybrid, iterative RAG | XGBoost / MLP / BERT on query + corpus features | no (labels from a GPT-4o judge) |
| RouteRAG ([arXiv 2512.09487](https://arxiv.org/html/2512.09487v1)) | passage, graph (HippoRAG 2) or hybrid, per reasoning step | Qwen2.5 policy trained with GRPO | yes |
| GraphRAG-Router ([arXiv 2604.16401](https://arxiv.org/pdf/2604.16401)) | five GraphRAG systems and five generator LLMs | Qwen2.5-3B trained with SFT + GRPO | yes |
| HippoRAG 2 ([arXiv 2502.14802](https://arxiv.org/abs/2502.14802)) | none (one graph system) | n/a | LLM builds the graph |

Two gaps remain that this repository can fill without paid compute:

1. Every router above decides from the **query alone** (text, embedding, syntax,
   or an LLM reading it), sometimes plus static corpus statistics. None measures
   whether signals from a **cheap first-stage retrieval that is run anyway**
   (score margins, how well the top passages link in the graph, whether the
   query's entities are in the graph) predict when the graph walk pays off.
2. The cost side is usually LLM cost. Retrieval latency, and the trade-off curve
   between "share of queries sent to the graph" and quality, is rarely reported
   with confidence intervals.

## Claim and research questions

**Claim (to be tested, not assumed).** On multi-hop retrieval, a router that
reads post-retrieval signals from the hybrid first stage chooses graph expansion
better than a router that reads the query alone, at every graph budget, and the
learned policy transfers across datasets better than a tuned threshold.

- **RQ1. Does graph expansion help, and where?** Hybrid vs graph-hybrid-PPR per
  dataset and per query, with paired significance (HotpotQA, 2Wiki, MuSiQue in
  the HippoRAG 2 setting; SciFact, NFCorpus and FiQA as single-hop controls).
- **RQ2. Which signals predict the gain?** Query-only features vs
  post-retrieval features, compared by ranking AUC of the predicted gain and by
  the area under the budget curve, 5-fold cross-validated.
- **RQ3. What does a budget buy?** Quality as a function of the share of queries
  sent to the graph (0 to 100 %), against always-hybrid, always-graph and an
  oracle.
- **RQ4. Does it transfer?** Train the router on two multi-hop sets, test on the
  third.
- **RQ5. How far is a CPU-only, LLM-free stack from published systems?** Our
  Recall@5 next to the numbers HippoRAG 2 publishes for the same 1,000 queries
  and corpora (`results/published_hipporag2.json`).

## Protocol

| Item | Choice | Where |
|---|---|---|
| Multi-hop data | HippoRAG 2 release: 1,000 queries each, corpora of 9,811 / 6,119 / 11,656 passages (same as their Table 1), pinned Hub revision and file hashes | `scripts/prepare_multihop.py`, `data/beir/*/SOURCE.json` |
| Single-hop controls | BEIR SciFact, NFCorpus, FiQA | `benchmarks/run_benchmark.py` |
| Retrieval metrics | nDCG@10, Recall@2/5/10/100, MRR@10 | `src/neuralsearch/eval/metrics.py` |
| Answer metrics | AnswerRecall@k (gold answer string in top k), EM / F1 when a reader is run | `src/neuralsearch/eval/answers.py` |
| Significance | paired bootstrap (10k) and randomization test, Holm correction over all comparisons in a table | `src/neuralsearch/eval/significance.py` |
| Router evaluation | 5-fold CV, fixed seed; policies: fixed margin, tuned margin, learned query-only, learned post-retrieval; budget curves; cross-dataset transfer | `src/neuralsearch/eval/routing_study.py`, `benchmarks/router_study.py` |
| Fusion | RRF vs convex combination with fixed, tuned and per-query predicted weights, 5-fold CV | `src/neuralsearch/eval/fusion_study.py` |
| Hardware | GitHub-hosted 4-core AMD EPYC runner, no GPU; every record stores CPU, git SHA and command | `.github/workflows/benchmark.yml` |

## Threats to validity

- **Graph quality.** Our graph is built with a light extractor, not an LLM. A
  negative result for the graph could be a result about this graph. The paper
  must say so, and an LLM-built graph (limitation 7) is the experiment that
  would settle it.
- **Published numbers are not reproduced.** HippoRAG 2 numbers are copied from
  the paper; we use the same queries and corpora but different encoders and no
  LLM. They are context, not a head-to-head run.
- **No reader by default.** Answer metrics without an LLM reader are limited to
  AnswerRecall@k. EM/F1 need a reader run (paid or a local model on a GPU).
- **Small sets.** 1,000 queries per set; all claims come with confidence
  intervals and corrected p-values, and differences inside the interval are
  reported as ties.
- **Same labels for tuning and testing** is avoided by cross-validation; the old
  single threshold (0.02) is kept only as a baseline.

## Status

Each item maps to the limitation list from the A*/Q1 review.

| # | Limitation | Status |
|---|---|---|
| 1 | No novel claim | Claim and RQs above, positioned against six papers |
| 2 | Thin router evidence | Learned router, CV, budget curves, transfer, significance: code done, runs in progress |
| 3 | Small multi-hop data | HippoRAG 2 1k sets (3 × 1,000 queries, full corpora) |
| 4 | No published baselines | Published HippoRAG 2 table stored; LLM systems not re-run (needs paid compute) |
| 5 | Patchy statistics | Bootstrap + randomization + Holm in every report table |
| 6 | One encoder | bge-small/base/large, e5-base/large |
| 7 | Shallow graph | Query-entity seeding added; LLM-built graph needs paid compute |
| 8 | Graph rarely pays off | Answered by RQ1–RQ3 |
| 9 | No answer metrics | AnswerRecall@k, EM, F1, contains |
| 10 | Fixed RRF fusion | Fusion study with per-query weights |
| 11 | Slow reranking | int8, length-sorted batches, cascade; speed study |
| 12 | CPU only | Still CPU only; GPU runs need paid compute |
