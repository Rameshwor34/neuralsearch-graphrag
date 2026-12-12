# Benchmark results

### fiqa

| Config | nDCG@10 | Recall@100 | MRR@10 | P@10 | p95 (ms) | QPS | Index (MB) | Build (s) |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.2322 | 0.4930 | 0.2872 | 0.0640 | 16.4 | 107.1 | 82.9 | 23.6 |

_Run 2026-12-11T15:22:28+00:00 · git 540b7c8951326084d33e1c98e07a7d6c681a0bb7 (dirty) · Intel64 Family 6 Model 183 Stepping 1, GenuineIntel · torch 2.15.0+cpu · seed 42_

### hotpotqa-mini

| Config | nDCG@10 | Recall@100 | MRR@10 | P@10 | p95 (ms) | QPS | Index (MB) | Build (s) |
|---|---|---|---|---|---|---|---|---|
| graph-hybrid-ppr | 0.8268 | 0.9960 | 0.8987 | 0.1864 | 128.1 | 9.1 | 0.0 | 0.0 |
| hybrid-rrf | 0.8259 | 0.9880 | 0.8931 | 0.1864 | 112.7 | 9.8 | 0.0 | 0.0 |
| bm25 | 0.7393 | 0.9680 | 0.8327 | 0.1708 | 2.4 | 831.0 | 3.1 | 1.5 |

_Run 2026-12-11T15:37:23+00:00 · git 16eb1160cf5317ff31533ecd933cb7c6a67640ad (dirty) · Intel64 Family 6 Model 183 Stepping 1, GenuineIntel · torch 2.15.0+cpu · seed 42_

### scifact

| Config | nDCG@10 | Recall@100 | MRR@10 | P@10 | p95 (ms) | QPS | Index (MB) | Build (s) |
|---|---|---|---|---|---|---|---|---|
| dense-bge-small-en-v1.5-flat | 0.7127 | 0.9417 | 0.6822 | 0.0943 | 121.5 | 5.1 | 8.0 | 0.0 |
| dense-bge-small-en-v1.5-hnswlib | 0.7127 | 0.9417 | 0.6822 | 0.0943 | 116.3 | 10.0 | 9.3 | 0.9 |
| dense-bge-small-en-v1.5-own-hnsw | 0.7127 | 0.9417 | 0.6822 | 0.0943 | 40.8 | 34.6 | 10.1 | 233.3 |
| graph-hybrid-ppr | 0.7030 | 0.9683 | 0.6703 | 0.0917 | 406.9 | 2.8 | 0.0 | 0.0 |
| hybrid-rrf | 0.7009 | 0.9617 | 0.6657 | 0.0923 | 29.5 | 42.5 | 0.0 | 0.0 |
| hybrid-rrf-rerank | 0.6954 | 0.9463 | 0.6636 | 0.0927 | 11389.3 | 0.1 | 0.0 | 0.0 |
| bm25 | 0.6611 | 0.8852 | 0.6304 | 0.0857 | 2.8 | 682.4 | 11.3 | 4.1 |

_Run 2026-12-11T14:27:59+00:00 · git eec03770f801278918d44345c72a49e73bb6a26d (dirty) · Intel64 Family 6 Model 183 Stepping 1, GenuineIntel · torch 2.15.0+cpu · seed 42_

## HNSW recall vs QPS

### HNSW sweep (scifact, M=32, efConstruction=200, 5183 vectors, 60 queries)

| Backend | efSearch | Recall@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|
| faiss-hnsw | 10 | 0.9117 | 4128 | 1.3 | 9.3 |
| faiss-hnsw | 20 | 0.9567 | 3542 | 1.3 | 9.3 |
| faiss-hnsw | 40 | 0.9883 | 2354 | 1.3 | 9.3 |
| faiss-hnsw | 80 | 0.9983 | 1745 | 1.3 | 9.3 |
| faiss-hnsw | 160 | 1.0000 | 945 | 1.3 | 9.3 |
| faiss-hnsw | 320 | 1.0000 | 521 | 1.3 | 9.3 |
| hnswlib | 10 | 0.9200 | 5086 | 0.6 | 9.3 |
| hnswlib | 20 | 0.9767 | 3669 | 0.6 | 9.3 |
| hnswlib | 40 | 0.9850 | 2475 | 0.6 | 9.3 |
| hnswlib | 80 | 0.9967 | 1616 | 0.6 | 9.3 |
| hnswlib | 160 | 1.0000 | 1002 | 0.6 | 9.3 |
| hnswlib | 320 | 1.0000 | 687 | 0.6 | 9.3 |
| own-hnsw-python | 10 | 0.9667 | 295 | 257.8 | 10.1 |
| own-hnsw-python | 20 | 0.9917 | 202 | 257.8 | 10.1 |
| own-hnsw-python | 40 | 0.9983 | 132 | 257.8 | 10.1 |
| own-hnsw-python | 80 | 1.0000 | 84 | 257.8 | 10.1 |
| own-hnsw-python | 160 | 1.0000 | 56 | 257.8 | 10.1 |
| own-hnsw-python | 320 | 1.0000 | 37 | 257.8 | 10.1 |

