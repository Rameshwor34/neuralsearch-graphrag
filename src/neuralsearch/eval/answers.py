"""Answer metrics against reference answers: exact match, token F1, answer recall.

These follow the SQuAD evaluation script, which HotpotQA, 2WikiMultiHopQA,
MuSiQue and the HippoRAG papers all use: lowercase, drop punctuation, drop the
articles *a*, *an* and *the*, collapse whitespace, then compare. A question with
several reference answers (MuSiQue lists aliases) takes the best score.

``answer_recall`` needs no generator at all. It asks whether any reference
answer appears in the top-k retrieved passages, the "top-k accuracy" of the
DPR paper. On a CPU-only run that is the honest upper bound on what a reader
model could answer from the retrieved text.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Callable, Iterable, Sequence

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    """SQuAD normalisation: lower case, no punctuation, no articles, single spaces."""
    text = text.lower().translate(_PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
    pred = normalize_answer(prediction).split()
    ref = normalize_answer(gold).split()
    if not pred or not ref:
        return float(pred == ref)
    # SQuAD-style yes/no questions score only on an exact match.
    if (pred in (["yes"], ["no"]) or ref in (["yes"], ["no"])) and pred != ref:
        return 0.0
    common = Counter(pred) & Counter(ref)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(pred)
    recall = same / len(ref)
    return 2 * precision * recall / (precision + recall)


def best(metric: Callable[[str, str], float], prediction: str, golds: Iterable[str]) -> float:
    """The best score of ``prediction`` over the reference answers (0 with none)."""
    return max((metric(prediction, gold) for gold in golds), default=0.0)


def answer_in_text(golds: Iterable[str], texts: Sequence[str]) -> bool:
    """True when a normalised reference answer occurs as whole words in a text."""
    haystacks = [f" {normalize_answer(text)} " for text in texts]
    for gold in golds:
        needle = normalize_answer(gold)
        if needle and any(f" {needle} " in hay for hay in haystacks):
            return True
    return False


def answer_recall(golds: Iterable[str], ranked_texts: Sequence[str], k: int) -> float:
    """1.0 when a reference answer is in the top ``k`` passages, else 0.0."""
    return float(answer_in_text(list(golds), ranked_texts[:k]))


def score(prediction: str, golds: Sequence[str]) -> dict[str, float]:
    """Exact match, F1 and containment of one prediction."""
    return {
        "em": best(exact_match, prediction, golds),
        "f1": round(best(token_f1, prediction, golds), 6),
        "contains": float(answer_in_text(golds, [prediction])),
    }
