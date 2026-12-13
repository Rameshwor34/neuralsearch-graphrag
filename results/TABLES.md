# Benchmark results

### fiqa

| Config | nDCG@10 | Recall@100 | MRR@10 | P@10 | p95 (ms) | QPS | Index (MB) | Build (s) |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.2322 | 0.4930 | 0.2872 | 0.0640 | 16.4 | 107.1 | 82.9 | 23.6 |

_Run 2026-12-11T15:22:28+00:00 · git 540b7c8951326084d33e1c98e07a7d6c681a0bb7 (dirty) · Intel64 Family 6 Model 183 Stepping 1, GenuineIntel · torch 2.15.0+cpu · seed 42_

### hotpotqa-mini

| Config | nDCG@10 | Recall@100 | MRR@10 | P@10 | p95 (ms) | QPS | Index (MB) | Build (s) |
|---|---|---|---|---|---|---|---|---|
| graph-hybrid-ppr | 0.8273 | 0.9960 | 0.8987 | 0.1868 | 138.5 | 8.7 | 0.0 | 0.0 |
| hybrid-rrf | 0.8259 | 0.9880 | 0.8931 | 0.1864 | 118.3 | 4.0 | 0.0 | 0.0 |
| bm25 | 0.7393 | 0.9680 | 0.8327 | 0.1708 | 2.7 | 628.7 | 3.1 | 1.6 |

_Run 2026-12-12T12:08:41+00:00 · git 3959ec4cccd6d308e53d8a22929d5d06f0a3e719 (dirty) · Intel64 Family 6 Model 183 Stepping 1, GenuineIntel · torch 2.15.0+cpu · seed 42_

### scifact

| Config | nDCG@10 | Recall@100 | MRR@10 | P@10 | p95 (ms) | QPS | Index (MB) | Build (s) |
|---|---|---|---|---|---|---|---|---|
| dense-bge-small-en-v1.5-flat | 0.7127 | 0.9417 | 0.6822 | 0.0943 | 164.2 | 5.3 | 8.0 | 0.0 |
| dense-bge-small-en-v1.5-hnswlib | 0.7127 | 0.9417 | 0.6822 | 0.0943 | 135.0 | 8.8 | 9.3 | 0.7 |
| dense-bge-small-en-v1.5-own-hnsw-cpp | 0.7127 | 0.9417 | 0.6822 | 0.0943 | 124.4 | 11.3 | 10.1 | 2.6 |
| dense-bge-small-en-v1.5-own-hnsw-python | 0.7127 | 0.9417 | 0.6822 | 0.0943 | 128.1 | 10.2 | 10.1 | 203.6 |
| graph-hybrid-ppr | 0.7028 | 0.9617 | 0.6697 | 0.0920 | 364.0 | 3.0 | 0.0 | 0.0 |
| hybrid-rrf | 0.7009 | 0.9617 | 0.6657 | 0.0923 | 39.3 | 34.0 | 0.0 | 0.0 |
| hybrid-rrf-rerank | 0.6954 | 0.9463 | 0.6636 | 0.0927 | 11389.3 | 0.1 | 0.0 | 0.0 |
| bm25 | 0.6611 | 0.8852 | 0.6304 | 0.0857 | 3.9 | 481.2 | 11.3 | 4.2 |

_Run 2026-12-12T11:52:32+00:00 · git 3959ec4cccd6d308e53d8a22929d5d06f0a3e719 (dirty) · Intel64 Family 6 Model 183 Stepping 1, GenuineIntel · torch 2.15.0+cpu · seed 42_

## HNSW recall vs QPS

### HNSW sweep (scifact, M=32, efConstruction=200, 5183 vectors, 60 queries)

| Backend | efSearch | Recall@10 | QPS | Build (s) | Index (MB) |
|---|---|---|---|---|---|
| faiss-hnsw | 10 | 0.9117 | 4506 | 1.9 | 9.3 |
| faiss-hnsw | 20 | 0.9567 | 3534 | 1.9 | 9.3 |
| faiss-hnsw | 40 | 0.9883 | 2446 | 1.9 | 9.3 |
| faiss-hnsw | 80 | 0.9983 | 1629 | 1.9 | 9.3 |
| faiss-hnsw | 160 | 1.0000 | 939 | 1.9 | 9.3 |
| faiss-hnsw | 320 | 1.0000 | 505 | 1.9 | 9.3 |
| hnswlib | 10 | 0.9217 | 4674 | 0.8 | 9.3 |
| hnswlib | 20 | 0.9750 | 3380 | 0.8 | 9.3 |
| hnswlib | 40 | 0.9850 | 2388 | 0.8 | 9.3 |
| hnswlib | 80 | 0.9967 | 1635 | 0.8 | 9.3 |
| hnswlib | 160 | 1.0000 | 1053 | 0.8 | 9.3 |
| hnswlib | 320 | 1.0000 | 722 | 0.8 | 9.3 |
| own-hnsw-cpp | 10 | 0.9533 | 3929 | 1.9 | 10.1 |
| own-hnsw-cpp | 20 | 0.9750 | 2900 | 1.9 | 10.1 |
| own-hnsw-cpp | 40 | 0.9833 | 2190 | 1.9 | 10.1 |
| own-hnsw-cpp | 80 | 0.9850 | 1355 | 1.9 | 10.1 |
| own-hnsw-cpp | 160 | 0.9850 | 910 | 1.9 | 10.1 |
| own-hnsw-cpp | 320 | 0.9850 | 654 | 1.9 | 10.1 |
| own-hnsw-python | 10 | 0.9667 | 295 | 253.0 | 10.1 |
| own-hnsw-python | 20 | 0.9917 | 198 | 253.0 | 10.1 |
| own-hnsw-python | 40 | 0.9983 | 128 | 253.0 | 10.1 |
| own-hnsw-python | 80 | 1.0000 | 83 | 253.0 | 10.1 |
| own-hnsw-python | 160 | 1.0000 | 56 | 253.0 | 10.1 |
| own-hnsw-python | 320 | 1.0000 | 37 | 253.0 | 10.1 |

