# Deploying the demo

Three options, in order of effort. The container path is verified locally; the
hosted paths need an account, so they are prepared but not executed here.

## 1. Docker (local or any VM)

```bash
docker compose up --build
# API + demo UI: http://127.0.0.1:8000
```

The image installs CPU PyTorch (no CUDA in the container), so encoding is slower
than on the GPU host but the API contract is identical. First start downloads the
encoder (~90 MB) and SciFact (~1 MB), then the embeddings and the entity graph are
cached in the `ns-cache` volume. The cache holds data only (NumPy arrays read
with `allow_pickle=False` and gzipped JSON for the graph), so a cache volume
shared with or restored from somewhere else cannot run code in the container. A
damaged or foreign cache file is rebuilt, not trusted; graph caches from before
this format (`*.pkl`) and version 1 graph JSON files are ignored, rebuilt and
rewritten in the current format.

How the image is built (`docker/Dockerfile`):

- **Two stages.** The builder compiles the C++ HNSW core and installs the package
  into `/opt/venv`; the runtime image is `python:3.12-slim` plus that virtualenv,
  with no compiler, CMake or source tree.
- **Non-root.** The server runs as user `app` (uid 1000). `docker-compose.yml`
  keeps data, cache and models in named volumes (`ns-data`, `ns-cache`,
  `hf-models`), which Docker creates with the right owner. If you bind-mount
  host folders instead, make them writable by uid 1000
  (`sudo chown -R 1000:1000 data cache`).
- **C++ core required by default.** The build fails if the extension does not
  compile or does not import from the installed package; pass
  `--build-arg REQUIRE_CPP=0` to allow the pure-Python HNSW instead.
- **Build arguments.** `EXTRAS` picks the optional extras (default
  `api,dense,rerank,graph`; `api,graph` gives a lean image without torch), and
  `TORCH_INDEX_URL` sets where torch comes from (the CPU index by default).
- **Health check** calls `/health/ready` with Python's `urllib`, so the runtime
  image needs no curl. It allows a 15-minute start period for the first model
  download.

The server starts at once and builds the indices in the background. While it
builds, `/health` says `"status": "starting"` with the seconds so far,
`/health/ready` answers 503, and search calls answer 503 with `Retry-After: 10`;
the demo page shows "starting…" and checks again every 5 s. With
`NEURALSEARCH_DATASET=scifact` the build takes 20–60 s on CPU after the models are
downloaded (the first start also downloads the encoder and reranker). If the build
fails, `/health` and `/health/ready` say `"failed"` with the reason, and the
container's health check stays unhealthy. Point a load balancer at
`/health/ready` and a restart policy at `/health/live`, which answers 200 as long
as the process runs. `NEURALSEARCH_LAZY_START=1` brings back the old behaviour of
building on the first request.

To serve your own documents, put them in `./corpus` next to
`docker-compose.yml`, then uncomment the `NEURALSEARCH_CORPUS` line and the
`./corpus:/app/corpus:ro` volume. A bad corpus (unreadable file, row without
text, duplicate ids) shows as `"failed"` in `/health` with the reason, and
searches return 503 with it.

### Access control

The API is open until you set keys. For anything reachable from outside your
machine, set at least `NEURALSEARCH_API_KEYS` (or mount a key file and point
`NEURALSEARCH_API_KEYS_FILE` at it) and a rate limit:

```yaml
    environment:
      NEURALSEARCH_API_KEYS_FILE: /run/secrets/neuralsearch_keys
      NEURALSEARCH_RATE_LIMIT: 60/minute
      NEURALSEARCH_CORS_ORIGINS: https://shop.example.com
```

Clients send `X-API-Key: <key>` or `Authorization: Bearer <key>`. The `/health`
probes and the demo page stay open; the page asks for a key the first time the API answers
401 and keeps it in that browser only. Keys are compared in constant time and
appear in metrics and logs only as a short hash.

Document changes (`POST /documents`, `DELETE /documents/{id}`) need a key that
may write. Give your back office its own key in `NEURALSEARCH_ADMIN_KEYS` and
keep the shop front on a read-only key in `NEURALSEARCH_API_KEYS`; when only
`NEURALSEARCH_API_KEYS` is set, every key may write. With no keys, writes are
refused unless `NEURALSEARCH_OPEN_WRITES=1`. Changes are kept in the cache
volume (`/app/cache/store/<corpus>/`): an append-only `log.jsonl` and one
`.npy` file of vectors per call. Back up that folder with the rest of the
volume; the next start replays it. To start again from the base corpus, delete
the folder.

To serve several customers from one container, mount a folder of corpora and
set `NEURALSEARCH_COLLECTIONS` to it; each subfolder or file becomes a named
collection with its own indexes and document log. Put `<collection> <key>`
lines in a file named by `NEURALSEARCH_COLLECTION_KEYS_FILE` so each customer's
key reaches only its own collection (see
[Several collections](../README.md#several-collections-in-one-service)).
Memory grows with the total number of passages; the models are loaded once.

Search, answer, compare, explain and communities calls run at most
`NEURALSEARCH_MAX_CONCURRENCY` at a time (default 4). A call that waits longer
than `NEURALSEARCH_REQUEST_TIMEOUT_S` (default 30) for a slot gets 503 with
`Retry-After`, and one that runs longer gets 504. The limits and the rate limit
are per uvicorn worker, so with `--workers 4` the totals are four times higher.

Inside a worker, concurrent requests share query-encoder batches (up to
`NEURALSEARCH_QUERY_BATCH`, 32), the two halves of a hybrid search run side by
side, and repeated searches come from a result cache
(`NEURALSEARCH_RESULT_CACHE_SIZE` entries for `NEURALSEARCH_RESULT_CACHE_TTL_S`
seconds). The cache is per worker and is cleared by any document change in that
worker; with several workers and the documents API, run one worker per
container so every change reaches the only cache. `/metrics` reports
`neuralsearch_result_cache_hits_total` and `_misses_total`.

### Logs and metrics

The image logs one JSON object per line to stderr (`NEURALSEARCH_LOG_FORMAT=json`):
one access line per request with method, route, status, duration and a hash
of the caller's key, plus start-up and error lines. Query text is never
logged. Every line written for a request carries its `request_id`, which is
also returned in the `X-Request-ID` header (send your own to trace a call
through your stack). Unhandled errors answer
`{"detail": "internal server error", "request_id": "..."}` and log the trace
once under that id.

Point Prometheus at `/metrics`. It answers during start-up too, so an alert
can tell a slow start from an outage:

| Series | Use |
|---|---|
| `neuralsearch_service_state{state}` | 1 for `starting`, `ready` or `failed` |
| `neuralsearch_mode_up{mode}` | 0 when a mode failed to load or is off |
| `neuralsearch_http_requests_total{method,route,status}` | traffic and error rate per route |
| `neuralsearch_http_request_duration_seconds` | latency histogram per route, for p50/p95/p99 |
| `neuralsearch_search_duration_seconds` / `neuralsearch_answer_duration_seconds` | latency histogram per mode |
| `neuralsearch_errors_by_mode_total{mode}` | failed searches and answers per mode |
| `neuralsearch_document_changes_total` | document adds and deletes applied |

For example, p95 search latency per mode:
`histogram_quantile(0.95, sum by (le, mode) (rate(neuralsearch_search_duration_seconds_bucket[5m])))`.

Each mode loads on its own. `NEURALSEARCH_REQUIRED_MODES` (default
`bm25,dense,hybrid`) lists the modes the service must have: if one fails, the
start stops and `/health/ready` gives the reason. Any other mode that fails
(for example the reranker when its model cannot be downloaded) is switched
off, logged at error level and listed under `disabled_modes` in `/health`.
Set `NEURALSEARCH_REQUIRED_MODES=bm25` to keep keyword search up when the
dense model is unavailable.

### Settings

All settings are environment variables; [`.env.example`](../.env.example)
lists each one with its default. Copy it to `.env` next to
`docker-compose.yml` and uncomment what you change. To check a configuration
before you deploy it:

```bash
docker run --rm --env-file .env neuralsearch:latest python -m neuralsearch.settings
```

It prints the values the service will use, with keys hidden, and exits 1
naming every bad value. The service runs the same check at start-up, so a typo
in a number or a choice fails at once with the variable's name in
`/health/ready`, not later on the first request.

Optional environment variables:

| Variable | Effect |
|---|---|
| `NEURALSEARCH_CORPUS` | your own documents (folder or `.jsonl`/`.csv`/`.txt`/`.md`/`.pdf` file); overrides the dataset |
| `NEURALSEARCH_CORPUS_NAME` | label for that corpus (defaults to the folder or file name) |
| `NEURALSEARCH_CHUNK_WORDS` / `NEURALSEARCH_CHUNK_OVERLAP` | passage size and overlap, `300` / `50` words |
| `NEURALSEARCH_DATASET` | BEIR benchmark to load when no corpus is set (`scifact` by default) |
| `NEURALSEARCH_MODEL` | encoder name (`bge-small-en-v1.5`) |
| `NEURALSEARCH_MODEL_REVISION` | Hugging Face commit or tag for that encoder (default: the commit pinned in `neuralsearch/models.py`) |
| `NEURALSEARCH_DEVICE` | `auto`, `cpu` or `cuda` |
| `NEURALSEARCH_DENSE_INDEX` | `auto` (exact below 50k passages, C++ HNSW above), or a fixed index such as `own-hnsw` |
| `NEURALSEARCH_HNSW_EF` | HNSW search effort (80); raise it for recall, lower it for speed |
| `NEURALSEARCH_LLM` | `ollama` turns on grounded prose answers; unset means extractive |
| `NEURALSEARCH_MIN_FAITHFULNESS` | a model answer less backed than this (0.6) by its cited passages is replaced by the extractive one |
| `NEURALSEARCH_ANSWER_MATCH` | `exact` (default) or `stem` word matching for answer coverage |
| `NEURALSEARCH_OLLAMA_HOST` / `NEURALSEARCH_OLLAMA_MODEL` | Ollama server (`OLLAMA_HOST`, else `http://127.0.0.1:11434`) and model (`llama3.2`) |
| `NEURALSEARCH_API_KEYS` / `NEURALSEARCH_API_KEYS_FILE` | API keys (comma-separated, or one per line in a file) |
| `NEURALSEARCH_RATE_LIMIT` | requests per key, for example `60/minute` |
| `NEURALSEARCH_CORS_ORIGINS` | browser origins allowed to call the API |
| `NEURALSEARCH_MAX_CONCURRENCY` / `NEURALSEARCH_REQUEST_TIMEOUT_S` | parallel heavy calls (4) and per-call time limit in seconds (30) |
| `NEURALSEARCH_REQUIRED_MODES` | modes that must load (`bm25,dense,hybrid`); `none` starts with whatever loads |
| `NEURALSEARCH_LOG_FORMAT` / `NEURALSEARCH_LOG_LEVEL` | `json` or `text` (the image uses `json`), and `INFO` or `DEBUG` |
| `NEURALSEARCH_LAZY_START` | `1` builds on the first request instead of at start-up |
| `NEURALSEARCH_METRICS_PUBLIC` | `1` keeps `/metrics` open for a scraper when keys are on |

### Reproducible builds

Two builds of the same commit produce the same image:

- **Libraries**: [`docker/constraints.txt`](../docker/constraints.txt) pins every
  Python package the image installs, and `TORCH_VERSION` pins torch. Pass
  `--build-arg PIN_DEPS=0` to resolve the newest allowed versions instead; the
  file's header says how to refresh it.
- **Base images**: `PYTHON_IMAGE` and `PYTHON_SLIM_IMAGE` name Python 3.12 by
  digest. To take an OS or Python patch, update both digests in one commit.
- **Models**: [`neuralsearch/models.py`](../src/neuralsearch/models.py) pins
  the Hugging Face commit of each model, and `NEURALSEARCH_MODEL_REVISION`
  overrides the encoder's. A model name alone would follow upstream `main`.
- **Embedding cache**: each cached vector file has a `.json` beside it with the
  model, its commit, the encoding settings and a sha256 of every passage. The
  vectors are reused only when all of these match, so an edited document or a
  new model commit is re-encoded instead of served stale. Writes go to a
  temporary file first, so a crash mid-write cannot leave a half file in use.
- **Benchmark data**: BEIR archives are checked against the sha256 in
  `KNOWN_SHA256` and deleted when they do not match.

## 2. Render

1. New → Web Service → connect `Rameshwor34/neuralsearch-graphrag`.
2. Environment: Docker, Dockerfile path `docker/Dockerfile`.
3. Instance: 2 GB RAM minimum (the encoder plus SciFact vectors fit in ~700 MB).
4. Health check path: `/health/ready`.
5. Environment variables: `NEURALSEARCH_DATASET=scifact`,
   `NEURALSEARCH_DEVICE=cpu`.

Free instances sleep; the first request after a sleep rebuilds the cache and is
slow. A persistent disk on `/app/cache` avoids re-encoding.

## 3. Hugging Face Spaces (Docker SDK)

1. Create a Space with the Docker SDK.
2. Push this repo as the Space remote (or copy `docker/Dockerfile` to the Space
   root and set `EXPOSE 7860`, `CMD ... --port 7860`).
3. `README.md` front matter for a Space:

```yaml
---
title: NeuralSearch
emoji: 🔎
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
---
```

4. Set `NEURALSEARCH_DEVICE=cpu` in the Space variables.

## Endpoint check

```bash
curl -s localhost:8000/health/ready   # 200 once the indices are built
curl -s localhost:8000/health | head -c 200
curl -s -X POST localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query": "does aspirin reduce the risk of colorectal cancer", "mode": "hybrid", "k": 3}'
curl -s -X POST localhost:8000/answer -H 'Content-Type: application/json' \
  -d '{"query": "does aspirin reduce the risk of colorectal cancer", "mode": "hybrid"}'
curl -s 'localhost:8000/communities?limit=3'
```

## Not deployed here

This machine has Docker Desktop but no hosting credentials, so nothing was
published. The container build and `/health` check are the verification that was
run; the hosted URLs are left to the owner of the accounts.
