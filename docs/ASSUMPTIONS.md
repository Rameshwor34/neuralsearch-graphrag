# Assumptions and decisions

Recorded when a choice had to be made without the user in the loop.

| # | Date | Decision | Reason | Revisit when |
|---|------|----------|--------|--------------|
| 1 | 2026-12-11 | BEIR SciFact and FiQA as the primary datasets | Public, small enough to index on 16 GB RAM, standard for the baselines in the spec | A larger corpus is needed |
| 2 | 2026-12-11 | `bge-small-en-v1.5` as the default encoder, `e5-small-v2` as the alternative | Same 384 dims, both fit in 8 GB VRAM, prefixes documented in one table | A stronger GPU encoder is affordable |
| 3 | 2026-12-11 | Lucene idf form by default; Robertson form behind a flag | Always positive, matches Lucene's `BM25Similarity`; Robertson exists only for the parity test | — |
| 4 | 2026-12-11 | No stemming in the tokenizer | Keeps the baseline easy to reproduce; SciFact's biomedical terms often stem badly | A Stemmer ablation is added |
| 5 | 2026-12-11 | Latency measured around a single `search()` call, including query encoding for dense modes | That is what a user waits for; index-only latency is reported separately in the sweep | — |
| 6 | 2026-12-11 | Parallel index builds (FAISS/hnswlib threads) left at their defaults; our HNSW is single-threaded | Keeps the comparison fair for build time; thread counts are recorded in the JSON | A threaded core is written |
| 7 | 2026-12-11 | Index memory is an analytic estimate (vectors + links), not RSS | RSS fluctuates with the allocator and the loaded model | A memory profiler pass is added |
| 8 | 2026-12-11 | Graph mode runs on SciFact and the multi-hop subsets, not on FiQA by default | Building a 57k-passage entity graph costs minutes and the FiQA questions are single-hop | FiQA graph build is timed and included |
| 9 | 2026-12-11 | Community summaries are extractive unless Ollama answers | No paid service, deterministic results, honest labelling of the method | A local generator model is installed |
| 10 | 2026-12-11 | Multi-hop corpus = distractor paragraphs of the sampled questions | Keeps the graph small while preserving genuine two-hop structure | Full HotpotQA corpus is indexed |
| 11 | 2026-12-11 | FiQA dense and hybrid rows are marked "not run", not estimated | 57,638 documents encode at 2.7 docs/s on this CPU = about 6 hours; the run was stopped at 2 % and the gap is documented in the README | A GPU is available, or a documented FiQA subset is chosen |
| 12 | 2026-12-11 | Entity extraction uses `spacy.blank("en")` with noun chunks; the graph benchmark default stays `blank` | `en_core_web_sm` was not installed then; on 2026-12-15 it was installed and measured (`graph_extractor_comparison.json`): 89,723 entities vs 39,961, +0.001 nDCG@10, same Recall@100, build 601 s vs 23.8 s | A faster or visibly better extractor is available |
| 13 | 2026-12-11 | The C++ HNSW core was not compiled at release 1.0 | No MSVC toolchain was on `PATH` at the time | **Resolved 2026-12-12**: VS 2022 Build Tools were already installed; the core is now built with `python scripts/build_cpp.py` and both cores are measured |
| 14 | 2026-12-12 | The answer layer is extractive unless `NEURALSEARCH_LLM=ollama` | No paid LLM and no assumption that a local model is installed; the extractive path is deterministic and its citations are valid by construction | A local model is always present, or answer quality is evaluated and needs generated prose |
| 15 | 2026-12-12 | Answer quality is not benchmarked | There is no labelled answer set in the repo, and the project rules forbid unmeasured claims; the layer is tested for citation validity, refusal and fallback only | A question/answer set with citations is added |
| 16 | 2026-12-15 | Query routing expands through the graph only when the top-2 hybrid scores are within 2 % of the top score | On SciFact and HotpotQA-mini this beats both fixed modes' nDCG@10 at lower mean latency than always-graph (`results/query_routing.json`); question-word and entity-count features barely correlated with the graph delta | A third query set or a larger multi-hop sample contradicts the threshold |
| 17 | 2026-12-15 | SPLADE benchmarks use `naver/splade_v2_distil` at 256 tokens and equal RRF weights; the code default stays the full cocondenser model | The full cocondenser model encoded SciFact at roughly 0.4 docs/s, too slow for this CPU; the distil variant finished in 42 minutes. Equal weights were near the best in the sweep, and a tuned weight would be fitted to the same 300 queries | A GPU run with the full model or a fresh query set changes the ranking |
