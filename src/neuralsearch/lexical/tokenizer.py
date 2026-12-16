"""Tokenizers for BM25 and highlighting, for English and for other scripts.

``ascii`` is the original tokenizer: lowercase runs of ``[a-z0-9]``. It drops
every letter outside English, so "café" becomes "caf", "naïve" splits in two,
and Nepali, Russian or Chinese text produces no tokens at all.

``unicode`` (the default) keeps every script:

- NFKC normalisation and case folding (full-width Latin letters become
  plain ones, "Straße" matches "strasse");
- accents on Latin letters are folded ("café" is "cafe"), but marks in other
  scripts are kept, because there they are part of the letter (the vowel signs
  in "नमस्ते" or the voicing marks in Japanese kana);
- a token is a run of letters, digits and combining marks, so words in
  Devanagari, Arabic or Thai stay whole; underscores and punctuation split;
- Chinese and Japanese, written without spaces, are cut into overlapping
  two-character pieces ("搜索引擎" is "搜索 索引 引擎"), the usual approach for
  word search without a dictionary.

On plain English text both give the same tokens.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from collections.abc import Iterator
from functools import lru_cache
from typing import Literal

TokenizerName = Literal["unicode", "ascii"]
TOKENIZERS: tuple[str, ...] = ("unicode", "ascii")

_ASCII_RE = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=1)
def _mark_class() -> str:
    """A regex class body for every combining mark (Mn, Mc, Me), built once."""
    ranges: list[tuple[int, int]] = []
    for code in range(sys.maxunicode + 1):
        if unicodedata.category(chr(code))[0] == "M":
            if ranges and ranges[-1][1] == code - 1:
                ranges[-1] = (ranges[-1][0], code)
            else:
                ranges.append((code, code))
    return "".join(
        re.escape(chr(a)) if a == b else f"{re.escape(chr(a))}-{re.escape(chr(b))}"
        for a, b in ranges
    )


@lru_cache(maxsize=1)
def _word_re() -> re.Pattern[str]:
    # [^\W_] is a letter or digit in any script; marks are added explicitly
    # because Python's \w does not count them.
    return re.compile(rf"(?:[^\W_]|[{_mark_class()}])+")


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x3040 <= code <= 0x30FF  # Hiragana, Katakana
        or 0x3400 <= code <= 0x4DBF  # CJK Extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0xF900 <= code <= 0xFAFF  # CJK Compatibility Ideographs
        or 0x20000 <= code <= 0x2FA1F  # CJK Extensions B and later
        or 0x31F0 <= code <= 0x31FF  # Katakana extension
    )


def _fold_latin_accents(text: str) -> str:
    """Drop combining marks that sit on a Latin letter; keep all others."""
    decomposed = unicodedata.normalize("NFD", text)
    out: list[str] = []
    base_is_latin = False
    for char in decomposed:
        if unicodedata.combining(char):
            if base_is_latin:
                continue
        else:
            base_is_latin = ord(char) < 0x0250 or 0x1E00 <= ord(char) <= 0x1EFF
        out.append(char)
    return unicodedata.normalize("NFC", "".join(out))


def normalize(text: str) -> str:
    """The text the unicode tokenizer reads: NFKC, case-folded, Latin accents off."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return _fold_latin_accents(folded) if not folded.isascii() else folded


def _cjk_pieces(token: str) -> Iterator[str]:
    """Split a token into its non-CJK runs and CJK character bigrams."""
    run: list[str] = []
    other: list[str] = []
    for char in token:
        if _is_cjk(char):
            if other:
                yield "".join(other)
                other = []
            run.append(char)
        else:
            if run:
                yield from _bigrams(run)
                run = []
            other.append(char)
    if run:
        yield from _bigrams(run)
    if other:
        yield "".join(other)


def _bigrams(chars: list[str]) -> Iterator[str]:
    if len(chars) == 1:
        yield chars[0]
        return
    for i in range(len(chars) - 1):
        yield chars[i] + chars[i + 1]


def tokenize(text: str, min_len: int = 1, mode: TokenizerName = "unicode") -> list[str]:
    """Split ``text`` into search tokens (see the module docstring)."""
    if mode == "ascii":
        return [tok for tok in _ASCII_RE.findall(text.lower()) if len(tok) >= min_len]
    if mode != "unicode":
        raise ValueError(f"unknown tokenizer {mode!r}; use one of {', '.join(TOKENIZERS)}")
    norm = normalize(text)
    if norm.isascii():
        return [tok for tok in _ASCII_RE.findall(norm) if len(tok) >= min_len]
    tokens: list[str] = []
    for word in _word_re().findall(norm):
        if any(_is_cjk(c) for c in word):
            tokens.extend(p for p in _cjk_pieces(word) if len(p) >= min_len)
        elif len(word) >= min_len:
            tokens.append(word)
    return tokens


def word_spans(text: str) -> Iterator[tuple[int, int, list[str]]]:
    """``(start, end, tokens)`` for each word of ``text``, in its own offsets.

    Used to highlight matches: the offsets point into the original text and
    ``tokens`` are what :func:`tokenize` makes of that word. In Chinese and
    Japanese each character is its own span, carrying the character pairs it
    belongs to, so a match marks just the matching characters.
    """
    for match in _word_re().finditer(text):
        word, base = match.group(), match.start()
        if not any(_is_cjk(c) for c in word):
            tokens = tokenize(word)
            if tokens:
                yield base, match.end(), tokens
            continue
        i = 0
        while i < len(word):
            j = i
            cjk = _is_cjk(word[i])
            while j < len(word) and _is_cjk(word[j]) == cjk:
                j += 1
            if cjk:
                run = word[i:j]
                for k in range(len(run)):
                    pairs = [run[k]] if len(run) == 1 else []
                    if k > 0:
                        pairs.append(run[k - 1 : k + 1])
                    if k + 1 < len(run):
                        pairs.append(run[k : k + 2])
                    yield base + i + k, base + i + k + 1, pairs
            elif tokens := tokenize(word[i:j]):
                yield base + i, base + j, tokens
            i = j
