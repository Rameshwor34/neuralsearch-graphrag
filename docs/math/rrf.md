# Reciprocal rank fusion

## Why fusion at all

Two retrievers return scores on incomparable scales: BM25 gives unbounded sums of
idf-weighted term matches, a cosine bi-encoder gives values in `[-1, 1]`. Summing
them directly lets whichever scale is larger dominate. Normalising per query is
possible (min-max or z-score) but unstable when a query has one very strong hit.

Reciprocal rank fusion (Cormack, Clarke & Buettcher, SIGIR 2009) throws the
scale away and keeps only the order:

```
RRF(d) = sum_{r in retrievers} w_r / (k + rank_r(d))
```

with `rank_r(d)` starting at 1 and `k = 60` in the paper.

## Why it works

The score of a document is bounded by `w_r / (k + 1)`, so a single retriever
cannot dominate unless it puts the document first in *several* lists. The `k`
term flattens the head: with `k = 60`, ranks 1 and 2 differ by less than 1.6 %,
so agreement across retrievers matters more than exact position within one list.
That is the property that makes RRF robust without any tuning.

Small `k` (say 10) sharpens the curve and trusts each list's head more. Large
`k` makes all ranks nearly equal, which degenerates towards "how many lists
contained this document". The ablation in `benchmarks/run_benchmark.py --ablation`
sweeps `k = 10, 30, 60, 100` and the table in `results/TABLES.md` shows the
measured effect.

## Implementation notes

* Fusion works on ranks only, so a retriever's internal scores never need to be
  comparable, and a broken retriever cannot inflate scores.
* Ties are broken by first appearance, which keeps the output deterministic.
* Each retriever is searched deeper than the returned list (default 100) before
  fusion. Fusing only the top 10 loses almost all of the benefit, because the
  second retriever's useful documents often sit at ranks 20–80.
* `weighted_fusion` is kept as the alternative: it normalises per list and sums
  raw scores. It preserves margin information but is sensitive to outliers, and
  the ablation can show which one wins on which dataset.
