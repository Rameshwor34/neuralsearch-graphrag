# Testing

## Commands

These run the same on Linux, macOS and Windows; each uses `.venv` when it
exists ([`scripts/dev.py`](../scripts/dev.py)).

```bash
python scripts/dev.py test                          # full suite
python scripts/dev.py test -- tests/test_rag.py -q  # one module
python scripts/dev.py check                         # lint, format, mypy, suite
python scripts/dev.py check --coverage              # plus the coverage gate
```

The CI workflow (`.github/workflows/ci.yml`) runs ruff (lint and format), mypy,
the C++ build and pytest with a coverage gate on Python 3.10 and 3.12, the
Playwright UI tests in Chromium, the same install, C++ build and checks on
Windows and macOS, and the Docker image with end-to-end and load
checks, for every push and pull request to `main`.

## What is covered

| File | Covers |
|---|---|
| `test_bm25.py` | term scoring, idf form, parity with `rank_bm25`, edge cases |
| `test_backends.py` | index registry, parity between flat/FAISS/hnswlib/own HNSW |
| `test_hnsw.py` | recall vs brute force, level law, graph invariants, C++/Python parity, raw-input normalisation |
| `test_rrf.py` | fusion maths, weights, depth, ties |
| `test_metrics.py` | nDCG, Recall, MRR, P@10, latency percentiles |
| `test_data.py` | BEIR parsing, qrels with spaces in ids, cache reuse |
| `test_corpus.py` | customer corpora: JSONL, CSV, text, Markdown and PDF loading, chunking with overlap, content fingerprints, error messages, serving BM25 over a customer corpus |
| `test_graph.py` | extraction and noise filter, extractor backend selection, bipartite build, community partition, PageRank retrieval, bridging path |
| `test_graph_cache.py` | graph cache round trip including per-passage entity counts, same retrieval after reload, pickles and truncated or malformed files refused without running them, old format versions refused, the runner rebuilding over a bad cache |
| `test_graph_incremental.py` | graph add, remove, replace (`update_passages`), drop/revive at the document-frequency cap, isolated passages, random changes and cache round trip: every edge weight and ranking equals a cold build |
| `test_routing.py` | query features, margin threshold decision, graph expand without a second base search |
| `test_splade.py` | sparse CSR packing, dot-product ranking, query cache, mask-aware SPLADE pooling, cache-key fields |
| `test_rag.py` | evidence numbering, dedupe, char budget, coverage/refusal, citation validation, LLM fallback |
| `test_security.py` | API keys (header, bearer, file), protected and public routes, rate limit and `Retry-After`, CORS, concurrency cap, 503 and 504 timeouts, unknown compare modes |
| `test_startup.py` | background build at start-up, 503 with `Retry-After` while starting, `/health/live` and `/health/ready`, failed builds reported with the reason, lazy start |
| `test_documents.py` | adding, replacing and deleting documents in every mode, chunked documents, answers quoting a new document, dense compaction, restart replay without re-encoding, `LiveIndex` graph and replay parity with cold rebuilds, damaged log lines, vector indexes growing in place, readers-writer lock, write permissions over HTTP |
| `test_bootstrap.py` | how `build_service` wires the modes, with a stand-in runner: hybrid fuses the served dense index, so documents added at run time reach it |
| `test_observability.py` | request ids (echoed, replaced when unsafe, on errors too), JSON access and error logs without query text, Prometheus histograms and counters, metrics during start-up, required and optional modes that fail to load |
| `test_settings.py` | every setting parses and fails with its name; all problems reported at once; typos warned; secrets hidden; the code, `.env.example` and the README list the same settings; one version source |
| `test_results.py` | result titles, document ids and metadata; highlight spans and windows; filters (case, lists, missing fields, booleans) on start-up and added documents; pages without gaps and the 1000-result limit; API validation; source file of folder corpora |
| `test_concurrency.py` | result cache expiry, eviction and the stale-write guard; concurrent queries share encoder batches, a lone query is not delayed, an encoder error reaches every waiter; parallel hybrid gives the same ranking faster; document changes clear cached searches |
| `test_guard.py` | instructions aimed at a model are flagged and ordinary text is not; passages cannot close their tags; the rules go in the system message; copied sentences score full support while invented and uncited ones do not; a planted passage never reaches the model; a drifting model answer is replaced; stem matching and its refusal note; light stemming; evaluation fields |
| `test_rerank.py` | the reranker reorders the first stage, blends scores, loads its model lazily at the pinned revision and falls back to CPU, with a stand-in model |
| `test_load_test.py` | the load-test script's percentiles, pass and fail gates, API key header, unique queries and cache share, against a small stand-in server |
| `test_bm25_incremental.py` | adding and removing BM25 documents in place: equal to a fresh build after random changes in both IDF modes, compaction, wrong texts refused, the rebuild fallback, and an update costing far less than a rebuild |
| `test_collections.py` | several collections in one service: finding them in a folder, name and key-file errors, routing every endpoint by `collection`, documents kept per collection, listing, health and metrics, keys that reach only their own collection, build order, shared models |
| `test_dev_script.py` | the cross-platform task runner: virtualenv paths on Windows, Linux and macOS, install and check commands, cleaning caches without touching `.venv`, dry runs |
| `test_tokenizer.py` | English gives the same tokens in both tokenizers; accents, case and full-width letters fold; Nepali, Russian and Arabic words stay whole; Chinese splits into character pairs; BM25 finds Nepali and Chinese documents; highlights mark the right words in French, Nepali and Chinese; the router counts words in any script; the tokenizer setting and the multilingual model |
| `test_integrity.py` | cached embeddings are reused only for the same model commit, settings and passage text; an edited passage, a new revision, a short vector file or a cache from an older version is re-encoded; revision pins and the Hugging Face cache lookup |
| `test_dense_index_choice.py` | which dense index the API builds: exact below the size threshold, C++ HNSW above it, fallbacks, forced kinds and HNSW parameters |
| `test_colbert.py` | ColBERT MaxSim ranking, dead passages and compaction, multi-passage add offsets, replacement by id, retriever mapping, stats |
| `test_evaluate_answers.py`, `test_qa_dataset.py` | answer evaluation over stub answerers; reference spans from BEIR, deterministic document order, JSONL round trip |
| `test_answer_eval.py`, `test_answer_metrics.py` | answer scoring fields and aggregation |
| `test_hyde.py` | hypothetical-answer retrieval, fallback on empty/error generation, vector pass-through, answerer without shared mutation |
| `test_conversation.py` | rolling context window, expiry, history/delete, session deleted during an in-flight answer |
| `test_decompose.py` | sub-question decomposition, citation remapping and evidence merge, reload of iterative evidence, low-coverage refusal |
| `test_llm_judge.py` | judge parsing, refusal evaluation, grounding and summary counts |
| `test_client.py` | typed client batch search, conversations, errors with request id, SSE streaming and plain-text endpoints |
| `test_experiment.py` | experiment creation, version bump, result filing and close |
| `test_api.py` | `/search`, `/search/batch`, `/compare`, `/explain`, `/answer`, `/answer/stream`, `/conversation/*`, `/communities`, `/metrics`, validation errors |
| `test_report.py` | result records and table generation |
| `test_ui_smoke.py` | the demo page in Chromium: answer with citations, citation jump, refusal badge, empty and over-long query errors, communities panel |

Tests that need the C++ extension skip when it is absent
(`@pytest.mark.skipif("cpp" not in available_backends())`), so a machine without a
compiler still runs a green suite. No test needs the network, a GPU or a model
download: the encoders and rerankers are replaced by stubs in the API tests and
not imported at all in the graph and RAG tests.

The browser tests need Playwright and its Chromium build, and skip when either is
missing (`pytest.importorskip`). They start their own uvicorn server on a free
loopback port with a stub service, so they are not skipped in CI when the browser
is installed there.

## Tests that are not here

* No committed reference-based answer quality result: `eval/qa_dataset.py`
  and `eval/llm_judge.py` build the harness and are covered by tests, but no
  fixed-judge measurement has been run yet. The reference-free support score
  and the injection guard are tested in `test_guard.py`.
* The load test (`benchmarks/load_test.py`) runs against the Docker image in CI,
  not in pytest; `test_load_test.py` checks the script itself.
* No full-corpus benchmark in CI: it takes hours on CPU. Benchmarks are run
  manually and their JSON records are committed instead.
