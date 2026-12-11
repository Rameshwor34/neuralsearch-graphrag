# Benchmark results

### fiqa

| Config | nDCG@10 | Recall@100 | MRR@10 | P@10 | p95 (ms) | QPS | Index (MB) | Build (s) |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.2322 | 0.4930 | 0.2872 | 0.0640 | 15.6 | 114.6 | 82.9 | 22.9 |

_Run 2026-12-11T13:50:45+00:00 · git d638b57f69441e14055e209572c26eb859bda9e9 (dirty) · Intel64 Family 6 Model 183 Stepping 1, GenuineIntel · torch 2.15.0+cpu · seed 42_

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

