# HNSW: layer sampling and the recall/latency trade-off

We implement HNSW twice — pure Python (`src/neuralsearch/hnsw/python_hnsw.py`)
and C++ (`cpp/hnsw/`) — and compare both to hnswlib and FAISS on the same
embeddings. This note records the math and what each parameter does to the
measured curves.

## 1. The graph

HNSW builds a hierarchy of proximity graphs. Layer 0 contains every point and is
dense; each higher layer contains an exponentially thinner sample. An insert
descends greedily from the top layer, then connects the new node to its `M`
nearest neighbours at each layer it belongs to.

Search is the reverse: greedy descent through the upper layers (one candidate,
no backtracking), then a bounded best-first search at layer 0 with a candidate
list of size `efSearch`.

## 2. Layer sampling

Each node draws a level from

```
level = floor(-ln(U) * mL),   U ~ Uniform(0, 1),   mL = 1 / ln(M)
```

so `P(level >= l) = M^{-l}`: each layer holds roughly `1/M` of the layer below.
With `M = 16` and 100 000 points the expected level-1 population is 6 250 and the
top layer holds a handful of nodes, which is what makes the greedy descent
`O(log N)` instead of `O(N)`.

The test `test_level_sampling_scale` checks the sample mean against the geometric
mean `1/(M-1)`; `test_level_histogram_is_geometric` checks the layer populations
on real inserted data.

## 3. Neighbour selection

Naively keeping the `M` closest points creates clusters that are locally dense but
globally disconnected. The heuristic (algorithm 4 in the paper) keeps a candidate
only if it is closer to the base point than to any already-selected neighbour:

```
keep c  <=>  for all s in selected: dist(c, s) > dist(c, q)
```

That preserves edges that point in new directions, which is what the greedy
descent needs. Both implementations use it, and the C++ core mirrors the Python
one line for line so the recall numbers are comparable.

## 4. The three parameters

| Param | Effect | Cost |
|---|---|---|
| `M` | links per node; higher = better recall, more memory and slower build | memory `~ M * 2 * 4` bytes per node per layer |
| `efConstruction` | candidate list while inserting; higher = better graph, slower build | build time grows sub-linearly |
| `efSearch` | candidate list while searching; higher = better recall, slower queries | query time grows roughly linearly in `ef` |

`efSearch` is the runtime dial: one index, many points on the recall/QPS curve.
The sweep in `benchmarks/run_benchmark.py --sweep` fixes `M = 32`,
`efConstruction = 200` and varies `efSearch` over `{10, 20, 40, 80, 160, 320}`,
measuring recall@10 against exact flat search and queries per second. The plot is
`results/recall_qps.png`.

## 5. What we expect, and what we measure

Theory says recall saturates in `efSearch`: once the candidate list exceeds the
size of the local neighbourhood, extra work buys nothing. It also says QPS falls
as `1/ef` and that the Python implementation is one to two orders of magnitude
slower per unit of work than the C++ one, because every distance is a numpy call
plus Python overhead.

The benchmark verifies both claims on SciFact and FiQA and reports them
honestly, including the case where our C++ core trails hnswlib (hnswlib has years
of SIMD and cache tuning that a 400-line core does not).

## 6. Distance

Vectors are L2-normalised at insert time, so cosine similarity is a dot product
and distance is `1 - dot`. The C++ core uses AVX2 fused multiply-add when the
compiler targets it (`/arch:AVX2` on MSVC, `-mavx2 -mfma` elsewhere) and falls
back to a scalar loop otherwise.
