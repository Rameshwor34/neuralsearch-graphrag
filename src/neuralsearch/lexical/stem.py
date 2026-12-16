"""A light English suffix stripper for matching word forms.

"reduce", "reduces", "reduced" and "reducing" should count as the same word
when the answer layer checks whether the evidence covers a question, and when
it checks whether an answer sentence is backed by its passage. A full Porter
stemmer would do, but it over-merges ("university" and "universe") and adds a
dependency; this strips only the endings that change the grammatical form.

Words that are not plain ASCII letters, and words of four letters or fewer,
come back unchanged, so other languages are compared by their exact tokens.
"""

from __future__ import annotations

from functools import lru_cache

# Longest first; each pair is (ending, replacement).
_ENDINGS: tuple[tuple[str, str], ...] = (
    ("ational", "ate"),
    ("ations", "ate"),
    ("ation", "ate"),
    ("ments", ""),
    ("ment", ""),
    ("ingly", ""),
    ("edly", ""),
    ("ings", ""),
    ("ing", ""),
    ("ies", "y"),
    ("ied", "y"),
    ("ed", ""),
    ("es", ""),
    ("ly", ""),
    ("s", ""),
)
_KEEP_S = ("ss", "us", "is", "ous")
_MIN_STEM = 3


@lru_cache(maxsize=65536)
def light_stem(word: str) -> str:
    """The shared stem of an English word form (lower-case input)."""
    if len(word) <= 4 or not word.isascii() or not word.isalpha():
        return word
    for ending, replacement in _ENDINGS:
        if not word.endswith(ending):
            continue
        if ending == "s" and word.endswith(_KEEP_S):
            return word
        stem = word[: -len(ending)] + replacement
        if len(stem) < _MIN_STEM:
            return word
        break
    else:
        stem = word
    # "reduce" and "reduc(ed)" meet at "reduc"; "running" and "run" at "run".
    if stem.endswith("e") and len(stem) > _MIN_STEM + 1:
        stem = stem[:-1]
    if len(stem) > _MIN_STEM and stem[-1] == stem[-2] and stem[-1] not in "lsz":
        stem = stem[:-1]
    return stem
