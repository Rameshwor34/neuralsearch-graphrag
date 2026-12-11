"""Reciprocal rank fusion (RRF) and simple score fusion.

RRF (Cormack et al., 2009) needs no score calibration across retrievers:

```
score(d) = sum_{r in retrievers} w_r / (k + rank_r(d)),   rank starting at 1
```

``k`` (=60 in the paper) damps the contribution of top ranks; a small ``k``
trusts the head of each list more. The derivation and a sensitivity sweep are in
``docs/math/rrf.md``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

Hit = tuple[str, float]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hit]],
    k: int = 60,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> list[Hit]:
    """Fuse several ranked lists into one, by descending RRF score.

    ``rankings`` must already be sorted best-first; scores inside them are
    ignored, only the ranks matter. Ties are broken by the first appearance.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")

    scores: dict[str, float] = defaultdict(float)
    first_seen: dict[str, int] = {}
    counter = 0
    seen_docs: set[str] = set()

    for idx, ranking in enumerate(rankings):
        weight = 1.0 if weights is None else float(weights[idx])
        if weight == 0.0:
            continue
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            if doc_id in seen_docs and rank > 1:
                pass  # duplicate inside one list: later occurrence still counts once
            scores[doc_id] += weight / (k + rank)
            if doc_id not in first_seen:
                first_seen[doc_id] = counter
                counter += 1
        seen_docs.update(doc_id for doc_id, _ in ranking)

    fused = sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))
    return fused[:top_k] if top_k is not None else fused


def rrf_from_run(
    run: Mapping[str, Mapping[str, float]], k: int = 60, top_k: int | None = None
) -> list[Hit]:
    """Fuse per-query score maps (one ranking per entry of ``run``)."""
    rankings = [sorted(scores.items(), key=lambda kv: -kv[1]) for scores in run.values()]
    return reciprocal_rank_fusion(rankings, k=k, top_k=top_k)


def weighted_fusion(
    rankings: Sequence[Sequence[Hit]],
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
    normalise: bool = True,
) -> list[Hit]:
    """Score fusion with optional min-max normalisation per list.

    Less robust than RRF when the retrievers' score scales differ, but it keeps
    the margin information that RRF throws away. The ablation table compares
    both.
    """
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")

    totals: dict[str, float] = defaultdict(float)
    for idx, ranking in enumerate(rankings):
        weight = 1.0 if weights is None else float(weights[idx])
        if not ranking:
            continue
        values = [score for _, score in ranking]
        if normalise:
            lo, hi = min(values), max(values)
            span = (hi - lo) or 1.0
            for doc_id, score in ranking:
                totals[doc_id] += weight * ((score - lo) / span)
        else:
            for doc_id, score in ranking:
                totals[doc_id] += weight * score

    fused = sorted(totals.items(), key=lambda kv: -kv[1])
    return fused[:top_k] if top_k is not None else fused
