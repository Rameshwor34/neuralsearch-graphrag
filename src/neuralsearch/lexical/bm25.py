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

The index can also change in place: :meth:`BM25Index.add` appends documents and
:meth:`BM25Index.remove` takes them out, and both leave every score exactly as a
full rebuild over the remaining documents would. Removed documents keep their
slot until :meth:`BM25Index.compact` drops the slots, which it does on its own
once a quarter of them are empty.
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


#: Compact once this share of slots belongs to removed documents (and at least
#: :data:`COMPACT_MIN_DEAD` of them), so removals stay cheap without letting
#: empty slots pile up.
COMPACT_DEAD_SHARE = 0.25
COMPACT_MIN_DEAD = 256


class BM25Index:
    """An inverted index with BM25 scoring.

    Memory is proportional to the number of (term, document) pairs. Postings are
    stored as two ``numpy`` arrays per term so scoring one query costs
    ``O(sum_t df(t))`` with no Python loop over documents.

    Each document has a slot (its position in :attr:`doc_ids`). A posting lists
    slots in increasing order. :attr:`n_docs` counts live documents only; a
    removed document's slot stays in :attr:`doc_ids` with ``alive`` false until
    the next compaction, and it appears in no posting, so it never scores.
    """

    def __init__(self, config: BM25Config | None = None) -> None:
        self.config = config or BM25Config()
        self.doc_ids: list[str] = []
        self.doc_len: np.ndarray = np.zeros(0, dtype=np.int64)
        self.alive: np.ndarray = np.zeros(0, dtype=bool)
        self.avgdl: float = 0.0
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.n_docs: int = 0
        self._total_len: int = 0
        self._slot: dict[str, int] = {}
        self._idf: dict[str, float] | None = None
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
        self.alive = np.ones(self.n_docs, dtype=bool)
        self._total_len = int(self.doc_len.sum())
        self._slot = {doc_id: slot for slot, doc_id in enumerate(ids)}
        self._set_avgdl()

        postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for term, pairs in postings_lists.items():
            arr = np.asarray(pairs, dtype=np.int64)
            order = np.argsort(arr[:, 0], kind="stable")
            postings[term] = (arr[order, 0], arr[order, 1])
        self.postings = postings
        self._idf = None
        return self

    # ------------------------------------------------------------- changing
    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._slot

    def add(self, doc_ids: Sequence[str], texts: Sequence[str]) -> int:
        """Append documents; returns how many were added.

        An id that is already in the index raises ``ValueError`` (remove it
        first), and so does an id that appears twice in ``doc_ids``. Each
        touched posting grows by one ``numpy`` concatenation, so the cost is
        ``O(sum of df over the new documents' terms)``, not a rebuild.
        """
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts must have the same length")
        fresh = [str(d) for d in doc_ids]
        if len(set(fresh)) != len(fresh):
            raise ValueError("doc_ids must be unique")
        clash = [d for d in fresh if d in self._slot]
        if clash:
            raise ValueError(f"already indexed: {clash[:3]}")
        if not fresh:
            return 0

        start = len(self.doc_ids)
        new_postings: dict[str, list[tuple[int, int]]] = {}
        lengths: list[int] = []
        for offset, text in enumerate(texts):
            counts = Counter(self._tokens(text))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                new_postings.setdefault(term, []).append((start + offset, tf))

        for term, pairs in new_postings.items():
            arr = np.asarray(pairs, dtype=np.int64)
            old = self.postings.get(term)
            if old is None:
                self.postings[term] = (arr[:, 0], arr[:, 1])
            else:
                # New slots are larger than every existing one, so the
                # concatenation keeps each posting sorted.
                self.postings[term] = (
                    np.concatenate([old[0], arr[:, 0]]),
                    np.concatenate([old[1], arr[:, 1]]),
                )

        for offset, doc_id in enumerate(fresh):
            self._slot[doc_id] = start + offset
        self.doc_ids.extend(fresh)
        self.doc_len = np.concatenate([self.doc_len, np.asarray(lengths, dtype=np.int64)])
        self.alive = np.concatenate([self.alive, np.ones(len(fresh), dtype=bool)])
        self.n_docs += len(fresh)
        self._total_len += int(sum(lengths))
        self._set_avgdl()
        self._idf = None
        return len(fresh)

    def remove(self, doc_ids: Sequence[str], texts: Sequence[str]) -> int:
        """Take documents out; returns how many were removed.

        ``texts`` must be the texts the documents were indexed with: they say
        which postings to touch, so a removal costs ``O(sum of df over the
        document's terms)`` instead of a scan of every posting. Ids that are not
        in the index are skipped. When a text does not match what was indexed,
        ``ValueError`` is raised and the index is left unchanged.
        """
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts must have the same length")
        plan: list[tuple[int, set[str]]] = []
        for doc_id, text in zip(doc_ids, texts, strict=True):
            slot = self._slot.get(str(doc_id))
            if slot is None:
                continue
            tokens = self._tokens(text)
            terms = set(tokens)
            if len(tokens) != int(self.doc_len[slot]) or not all(
                self._holds(term, slot) for term in terms
            ):
                raise ValueError(f"text of {doc_id!r} does not match the indexed text")
            plan.append((slot, terms))
        if not plan:
            return 0

        by_term: dict[str, list[int]] = {}
        for slot, terms in plan:
            for term in terms:
                by_term.setdefault(term, []).append(slot)
        for term, slots in by_term.items():
            ids, tfs = self.postings[term]
            keep = ~np.isin(ids, np.asarray(slots, dtype=np.int64))
            if keep.any():
                self.postings[term] = (ids[keep], tfs[keep])
            else:
                del self.postings[term]

        for slot, _ in plan:
            self.alive[slot] = False
            self._slot.pop(self.doc_ids[slot], None)
            self._total_len -= int(self.doc_len[slot])
        self.n_docs -= len(plan)
        self._set_avgdl()
        self._idf = None
        self._maybe_compact()
        return len(plan)

    def compact(self) -> int:
        """Drop the slots of removed documents; returns how many were dropped.

        Live documents keep their relative order, so ranking and tie-breaking
        match a fresh build over the same documents.
        """
        dead = len(self.doc_ids) - self.n_docs
        if dead == 0:
            return 0
        new_slot = np.cumsum(self.alive) - 1
        self.postings = {term: (new_slot[ids], tfs) for term, (ids, tfs) in self.postings.items()}
        self.doc_ids = [d for d, keep in zip(self.doc_ids, self.alive, strict=True) if keep]
        self.doc_len = self.doc_len[self.alive]
        self.alive = np.ones(len(self.doc_ids), dtype=bool)
        self._slot = {doc_id: slot for slot, doc_id in enumerate(self.doc_ids)}
        return dead

    @property
    def dead(self) -> int:
        """Slots held by removed documents that a compaction would drop."""
        return len(self.doc_ids) - self.n_docs

    def _maybe_compact(self) -> None:
        dead = self.dead
        if dead >= COMPACT_MIN_DEAD and dead >= COMPACT_DEAD_SHARE * len(self.doc_ids):
            self.compact()

    def _holds(self, term: str, slot: int) -> bool:
        posting = self.postings.get(term)
        if posting is None:
            return False
        ids = posting[0]
        at = int(np.searchsorted(ids, slot))
        return at < len(ids) and int(ids[at]) == slot

    def _set_avgdl(self) -> None:
        self.avgdl = self._total_len / self.n_docs if self.n_docs else 0.0

    # ------------------------------------------------------------------ idf
    @property
    def idf(self) -> dict[str, float]:
        """IDF per term, computed on first use after each change."""
        if self._idf is None:
            self._idf = self._compute_idf()
        return self._idf

    def _raw_idf(self, df: float) -> float:
        n = self.n_docs
        if self.config.idf_mode == "lucene":
            return math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        return math.log((n - df + 0.5) / (df + 0.5))

    def _compute_idf(self) -> dict[str, float]:
        raw = {term: self._raw_idf(float(len(tfs))) for term, (_, tfs) in self.postings.items()}
        if self.config.idf_mode == "robertson":
            avg = sum(raw.values()) / max(len(raw), 1)
            floor = self.config.epsilon * avg
            return {term: (value if value > 0 else floor) for term, value in raw.items()}
        return raw

    def _term_idf(self, term: str, df: int) -> float:
        # Lucene IDF depends only on df and N, so a query right after a change
        # needs no pass over the whole vocabulary. The Robertson floor needs the
        # mean over all terms, so it goes through the cached table.
        if self.config.idf_mode == "lucene" and self._idf is None:
            return self._raw_idf(float(df))
        return self.idf[term]

    # ---------------------------------------------------------------- scoring
    def scores(self, query: str) -> np.ndarray:
        """Dense BM25 score vector over all slots (used for ablations).

        Entry ``i`` belongs to ``doc_ids[i]``; removed documents score 0.
        """
        scores = np.zeros(len(self.doc_ids), dtype=np.float64)
        if self.n_docs == 0:
            return scores
        k1, b = self.config.k1, self.config.b
        norm = 1.0 - b + b * (self.doc_len / (self.avgdl or 1.0))
        for term in self._tokens(query):
            posting = self.postings.get(term)
            if posting is None:
                continue
            ids, tfs = posting
            idf = self._term_idf(term, len(ids))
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
        slots = len(self.doc_ids)
        k = min(top_k, self.n_docs)
        if k < slots:
            # The k-th best score; every document at or above it is a candidate,
            # so which of several tied documents make the cut never depends on
            # how argpartition happened to arrange them.
            kth = scores[np.argpartition(-scores, k - 1)[k - 1]]
            candidate = np.flatnonzero(scores >= max(kth, np.nextafter(min_score, np.inf)))
        else:
            candidate = np.flatnonzero(scores > min_score)
        # Highest score first; ties go to the earlier slot (the order documents
        # were indexed in), which a compaction or a rebuild keeps.
        order = np.lexsort((candidate, -scores[candidate]))
        return [(self.doc_ids[i], float(scores[i])) for i in candidate[order][:k]]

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
        size = self.doc_len.nbytes + self.alive.nbytes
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
            "removed_slots": self.dead,
            "index_size_bytes": self.index_size_bytes,
            "k1": self.config.k1,
            "b": self.config.b,
            "idf_mode": self.config.idf_mode,
        }
