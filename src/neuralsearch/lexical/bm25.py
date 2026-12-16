"""Okapi BM25, implemented from scratch.

Scoring function (per query ``q``, document ``d``):

```
score(q, d) = sum_{t in q} idf(t) * (tf(t, d) * (k1 + 1))
                                / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
```

where ``idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))`` (Lucene form, always
positive) or the classic Robertson form ``ln((N - df + 0.5) / (df + 0.5))`` with
negative values floored to ``epsilon * avg_idf`` (the ``rank_bm25`` behaviour,
kept only so the parity test can compare against it).

The derivation is in ``docs/math/bm25.md``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from neuralsearch.lexical.tokenizer import TokenizerName
from neuralsearch.lexical.tokenizer import tokenize as _tokenize

TokenMode = Literal["lucene", "robertson"]

_DEFAULT_STOPWORDS = frozenset(
    """a an and are as at be been but by for from had has have he her his i if in into is it
    its of on or she that the their then there these they this to was were will with""".split()
)


def tokenize(text: str, min_len: int = 1, mode: TokenizerName = "unicode") -> list[str]:
    """Split ``text`` into index terms (see :mod:`neuralsearch.lexical.tokenizer`).

    On plain English both modes match the ``rank_bm25`` default tokenizer:
    lowercase, punctuation separates tokens and is dropped. ``"unicode"`` also
    keeps letters from every script, folds accents and case, and splits CJK
    text into overlapping character pairs.
    """
    return _tokenize(text, min_len=min_len, mode=mode)


@dataclass(frozen=True)
class BM25Config:
    """BM25 hyperparameters.

    ``k1`` controls term-frequency saturation, ``b`` the length normalisation.
    Defaults follow the BEIR baseline (k1=0.9, b=0.4), which is stronger than the
    textbook 1.2/0.75 on short scientific abstracts.
    """

    k1: float = 0.9
    b: float = 0.4
    idf_mode: TokenMode = "lucene"
    epsilon: float = 0.25
    min_token_len: int = 1
    stopwords: bool = False
    tokenizer: TokenizerName = "unicode"

    def __post_init__(self) -> None:
        if self.k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0.0 <= self.b <= 1.0:
            raise ValueError("b must be in [0, 1]")


class BM25Index:
    """An inverted index with BM25 scoring.

    Memory is proportional to the number of (term, document) pairs. Postings are
    stored as two ``numpy`` arrays per term so scoring one query costs
    ``O(sum_t df(t))`` with no Python loop over documents.
    """

    def __init__(self, config: BM25Config | None = None) -> None:
        self.config = config or BM25Config()
        self.doc_ids: list[str] = []
        self.doc_len: np.ndarray = np.zeros(0, dtype=np.int64)
        self.avgdl: float = 0.0
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.idf: dict[str, float] = {}
        self.n_docs: int = 0
        self._stop = _DEFAULT_STOPWORDS if self.config.stopwords else frozenset()

    # ---------------------------------------------------------------- building
    def _tokens(self, text: str) -> list[str]:
        toks = tokenize(text, self.config.min_token_len, self.config.tokenizer)
        if self._stop:
            toks = [t for t in toks if t not in self._stop]
        return toks

    def build(self, doc_ids: Sequence[str], texts: Iterable[str]) -> BM25Index:
        """Build the index from parallel sequences of ids and raw texts."""
        if isinstance(texts, Sequence) and len(texts) != len(doc_ids):
            raise ValueError("doc_ids and texts must have the same length")

        postings_lists: dict[str, list[tuple[int, int]]] = {}
        lengths: list[int] = []
        ids: list[str] = []

        for idx, (doc_id, text) in enumerate(zip(doc_ids, texts, strict=False)):
            ids.append(str(doc_id))
            counts = Counter(self._tokens(text))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                postings_lists.setdefault(term, []).append((idx, tf))

        self.n_docs = len(ids)
        self.doc_ids = ids
        self.doc_len = np.asarray(lengths, dtype=np.int64)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0

        postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for term, pairs in postings_lists.items():
            arr = np.asarray(pairs, dtype=np.int64)
            order = np.argsort(arr[:, 0], kind="stable")
            postings[term] = (arr[order, 0], arr[order, 1])
        self.postings = postings
        self.idf = self._compute_idf()
        return self

    def _compute_idf(self) -> dict[str, float]:
        n = self.n_docs
        raw: dict[str, float] = {}
        for term, (_, tfs) in self.postings.items():
            df = float(len(tfs))
            if self.config.idf_mode == "lucene":
                raw[term] = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            else:
                raw[term] = math.log((n - df + 0.5) / (df + 0.5))
        if self.config.idf_mode == "robertson":
            avg = sum(raw.values()) / max(len(raw), 1)
            floor = self.config.epsilon * avg
            return {term: (value if value > 0 else floor) for term, value in raw.items()}
        return raw

    # ---------------------------------------------------------------- scoring
    def scores(self, query: str) -> np.ndarray:
        """Dense BM25 score vector over the corpus (used for ablations)."""
        scores = np.zeros(self.n_docs, dtype=np.float64)
        if self.n_docs == 0:
            return scores
        k1, b = self.config.k1, self.config.b
        norm = 1.0 - b + b * (self.doc_len / (self.avgdl or 1.0))
        for term in self._tokens(query):
            posting = self.postings.get(term)
            if posting is None:
                continue
            ids, tfs = posting
            idf = self.idf[term]
            denom = tfs.astype(np.float64) + k1 * norm[ids]
            weights = idf * (tfs.astype(np.float64) * (k1 + 1.0)) / denom
            scores[ids] += weights
        return scores

    def search(
        self, query: str, top_k: int = 100, min_score: float = 0.0
    ) -> list[tuple[str, float]]:
        """Return ``(doc_id, score)`` pairs sorted by descending score."""
        scores = self.scores(query)
        if self.n_docs == 0 or top_k <= 0:
            return []
        k = min(top_k, self.n_docs)
        if k < self.n_docs:
            candidate = np.argpartition(-scores, k - 1)[:k]
        else:
            candidate = np.arange(self.n_docs)
        candidate = candidate[scores[candidate] > min_score]
        order = np.argsort(-scores[candidate], kind="stable")
        return [(self.doc_ids[i], float(scores[i])) for i in candidate[order]]

    def search_batch(
        self,
        queries: Sequence[str],
        top_k: int = 100,
        progress: bool = False,
    ) -> list[list[tuple[str, float]]]:
        iterator: Iterable[str] = queries
        if progress:
            from tqdm import tqdm

            iterator = tqdm(queries, desc="bm25", unit="q")
        return [self.search(q, top_k=top_k) for q in iterator]

    # ---------------------------------------------------------------- metadata
    @property
    def term_count(self) -> int:
        return len(self.postings)

    @property
    def index_size_bytes(self) -> int:
        """Approximate in-memory size of the postings and id tables."""
        size = self.doc_len.nbytes
        for ids, tfs in self.postings.values():
            size += ids.nbytes + tfs.nbytes
        size += sum(len(term.encode()) + 16 for term in self.postings)
        size += sum(len(doc_id.encode()) + 49 for doc_id in self.doc_ids)
        return size

    def stats(self) -> dict[str, Any]:
        return {
            "documents": self.n_docs,
            "terms": self.term_count,
            "postings": int(sum(len(tfs) for _, tfs in self.postings.values())),
            "avg_doc_len": round(self.avgdl, 3),
            "index_size_bytes": self.index_size_bytes,
            "k1": self.config.k1,
            "b": self.config.b,
            "idf_mode": self.config.idf_mode,
        }
