"""Shaping search hits for clients: highlights, metadata filters and pages.

Kept apart from the service so each piece can be tested without indexes.

- :func:`highlight` picks the parts of a passage that contain the query's words
  and returns them with character spans, so a client can mark the words in its
  own markup (nothing here returns HTML).
- :func:`matches` checks a result's fields against a ``filters`` object.
- :func:`parent_id` maps a passage id (``doc#3``) back to its document.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from neuralsearch.api.store import CHUNK_SEPARATOR
from neuralsearch.lexical.tokenizer import tokenize, word_spans

#: Words too common to be worth marking in a snippet.
STOPWORDS = frozenset(
    "a an and are as at be but by do does for from had has have how i if in into is it its "
    "of on or that the their there these this to was were what when where which who why "
    "will with you your".split()
)

#: Shared prefix length that counts as the same word (refund / refunds / refunded).
STEM_PREFIX = 5
SNAP = 24

Scalar = str | int | float | bool | None


def parent_id(passage_id: str) -> str:
    """The document a passage belongs to: ``doc#3`` -> ``doc``; others unchanged."""
    head, sep, tail = passage_id.rpartition(CHUNK_SEPARATOR)
    return head if sep and head and tail.isdigit() else passage_id


def query_terms(query: str) -> set[str]:
    return {w for w in tokenize(query) if w not in STOPWORDS}


def _hit_one(token: str, terms: set[str]) -> str | None:
    if token in terms:
        return token
    if len(token) >= STEM_PREFIX:
        for term in terms:
            if len(term) >= STEM_PREFIX and term[:STEM_PREFIX] == token[:STEM_PREFIX]:
                return term
    return None


def _hit(tokens: Sequence[str], terms: set[str]) -> str | None:
    """The query term one of a word's ``tokens`` stands for, or ``None``."""
    for token in tokens:
        if (term := _hit_one(token, terms)) is not None:
            return term
    return None


def highlight(
    text: str, query: str, width: int = 220, max_snippets: int = 2
) -> list[dict[str, Any]]:
    """Up to ``max_snippets`` windows of ``text`` with the most query words.

    Each snippet is ``{"text", "start", "spans"}``: ``start`` is its offset in
    the passage and ``spans`` are ``[start, end]`` pairs inside the snippet,
    one per matched word. A passage with no query word gives ``[]``.
    """
    terms = query_terms(query)
    if not terms or not text:
        return []
    found = [
        (start, end, term)
        for start, end, tokens in word_spans(text)
        if (term := _hit(tokens, terms))
    ]
    if not found:
        return []
    # Touching matches (characters of one Chinese or Japanese word) become one span.
    merged: list[tuple[int, int, str]] = [found[0]]
    for start, end, term in found[1:]:
        if start == merged[-1][1]:
            merged[-1] = (merged[-1][0], end, merged[-1][2])
        else:
            merged.append((start, end, term))
    found = merged

    snippets: list[dict[str, Any]] = []
    taken: list[tuple[int, int]] = []
    for _ in range(max_snippets):
        best: tuple[int, int, int] | None = None  # (distinct terms, hits, window start)
        for start, _end, _term in found:
            lo = max(0, start - width // 5)
            if any(lo < b and lo + width > a for a, b in taken):
                continue
            inside = [f for f in found if f[0] >= lo and f[1] <= lo + width]
            score = (len({f[2] for f in inside}), len(inside), -lo)
            if best is None or score > best:
                best = score
        if best is None:
            break
        lo = -best[2]
        hi = min(len(text), lo + width)
        # Snap to whole words so a snippet never starts or ends mid-word. Text
        # without spaces (Chinese, Japanese) gives up after a few characters.
        floor, ceil = max(0, lo - SNAP), min(len(text), hi + SNAP)
        while lo > floor and not text[lo - 1].isspace():
            lo -= 1
        while hi < ceil and not text[hi].isspace():
            hi += 1
        spans = [[a - lo, b - lo] for a, b, _ in found if a >= lo and b <= hi]
        snippets.append({"text": text[lo:hi], "start": lo, "spans": spans})
        taken.append((lo, hi))
    snippets.sort(key=lambda s: s["start"])
    return snippets


def check_filters(filters: Mapping[str, Any]) -> None:
    """Reject filters a client cannot mean: nested objects or empty lists."""
    for name, wanted in filters.items():
        if not name:
            raise ValueError("filter names must not be empty")
        if isinstance(wanted, list):
            if not wanted:
                raise ValueError(f"filter {name!r} has an empty list")
            values: Sequence[Any] = wanted
        else:
            values = [wanted]
        for value in values:
            if not isinstance(value, Scalar):
                raise ValueError(f"filter {name!r} must be a value or a list of values")


def _same(actual: Any, wanted: Any) -> bool:
    if isinstance(actual, str) and isinstance(wanted, str):
        return actual.casefold() == wanted.casefold()
    if isinstance(actual, bool) or isinstance(wanted, bool):
        return actual is wanted
    return bool(actual == wanted)


def matches(fields: Mapping[str, Any], filters: Mapping[str, Any]) -> bool:
    """True when every filter matches: equal value, or any value of a list.

    Strings compare without regard to case. A field the result does not have
    never matches, so a filter on ``lang`` keeps only documents that have one.
    """
    for name, wanted in filters.items():
        if name not in fields:
            return False
        actual = fields[name]
        options = wanted if isinstance(wanted, list) else [wanted]
        if isinstance(actual, list):
            if not any(_same(a, w) for a in actual for w in options):
                return False
        elif not any(_same(actual, w) for w in options):
            return False
    return True
