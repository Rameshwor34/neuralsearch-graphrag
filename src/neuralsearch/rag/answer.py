"""Evidence-grounded answers over the retrieval stack.

This is the "G" in Graph-RAG: retrieval returns passages, and this module turns
them into an answer that is *traceable*. Every sentence carries a citation
marker that maps to a real ``doc_id`` in the corpus, so a reader can check the
claim. Two generators are supported:

* ``extractive`` -- deterministic, no model, no network. Sentences are scored by
  query-term overlap and rarity, then joined with their markers. This is the
  default and the fallback.
* ``ollama`` -- an optional local LLM (``llama3.2`` by default) writes the prose
  from the numbered evidence. Markers it invents are rejected, and an answer
  with no valid marker is reported as ungrounded instead of shown as fact.
  :mod:`neuralsearch.rag.guard` frames the passages as quoted data, withholds
  passages that try to instruct the model, and replaces an answer whose
  sentences are not backed by their cited passages.

The answer object also says how much of the query the evidence actually covers,
so "I found nothing relevant" is a first-class result rather than a silent
top-1 guess.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from neuralsearch.lexical.stem import light_stem
from neuralsearch.lexical.tokenizer import tokenize
from neuralsearch.rag.guard import (
    SYSTEM_PROMPT,
    Faithfulness,
    build_prompt,
    faithfulness,
    split_sentences,
    suspicious_phrases,
)
from neuralsearch.retrieval import Retriever

MatchMode = Literal["exact", "stem"]
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'-]+")

_MARKER_RE = re.compile(r"\[(\d{1,2})\]")
_STOPWORDS = frozenset(
    """a an and are as at be been but by can do does for from has have how i if in
    into is it its may not of on or our that the their them there these they this
    to was were what when where which who why will with without""".split()
)


def content_terms(text: str) -> list[str]:
    """Lower-cased query/content words with stopwords removed.

    English text keeps the measured word pattern (hyphenated and apostrophe
    words stay whole); text with any other script goes through the Unicode
    tokenizer so it has content words at all.
    """
    if text.isascii():
        words = [m.lower() for m in _WORD_RE.findall(text)]
    else:
        words = tokenize(text, min_len=2)
    return [w for w in words if w not in _STOPWORDS]


def _match_terms(text: str, match: MatchMode = "exact") -> set[str]:
    """Content words as compared: whole words, or stems so "reduces" meets "reduce"."""
    words = content_terms(text)
    return {light_stem(w) for w in words} if match == "stem" else set(words)


@dataclass
class Evidence:
    """One retrieved passage, numbered for citation."""

    marker: int
    doc_id: str
    rank: int
    score: float
    text: str
    snippet: str = ""
    # Phrases that address a language model; such a passage is never sent to one.
    suspicious: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "marker": self.marker,
            "doc_id": self.doc_id,
            "rank": self.rank,
            "score": round(float(self.score), 6),
            "snippet": self.snippet or self.text[:280],
            "withheld_from_model": bool(self.suspicious),
        }


@dataclass
class Answer:
    query: str
    mode: str
    answer: str
    method: str
    evidence: list[Evidence] = field(default_factory=list)
    latency_ms: float = 0.0
    coverage: float = 0.0
    cited: list[int] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    faithfulness: Faithfulness | None = None

    @property
    def insufficient(self) -> bool:
        """True when the system refused for lack of evidence (no answer given)."""
        return self.method == "none" or not self.evidence

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "answer": self.answer,
            "method": self.method,
            "insufficient_evidence": self.insufficient,
            "coverage": round(self.coverage, 3),
            "cited": self.cited,
            "latency_ms": round(self.latency_ms, 2),
            "evidence": [item.as_dict() for item in self.evidence],
            "notes": self.notes,
            "faithfulness": self.faithfulness.as_dict() if self.faithfulness else None,
        }


def _token_set(text: str) -> set[str]:
    return set(tokenize(text, min_len=2))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def build_evidence(
    hits: Sequence[tuple[str, float]],
    texts: Mapping[str, str],
    max_passages: int = 6,
    max_chars: int = 6000,
    duplicate_threshold: float = 0.85,
) -> list[Evidence]:
    """Number the hits, drop near-duplicates and stay inside a char budget."""
    evidence: list[Evidence] = []
    kept_tokens: list[set[str]] = []
    used = 0
    for rank, (doc_id, score) in enumerate(hits, start=1):
        text = (texts.get(doc_id) or "").strip()
        if not text:
            continue
        tokens = _token_set(text)
        if any(_jaccard(tokens, other) >= duplicate_threshold for other in kept_tokens):
            continue
        if evidence and used + len(text) > max_chars:
            break
        evidence.append(
            Evidence(
                marker=len(evidence) + 1,
                doc_id=doc_id,
                rank=rank,
                score=float(score),
                text=text,
                suspicious=suspicious_phrases(text),
            )
        )
        kept_tokens.append(tokens)
        used += len(text)
        if len(evidence) >= max_passages:
            break
    return evidence


def _scored_sentences(
    query_terms: Sequence[str], text: str, match: MatchMode = "exact"
) -> list[tuple[float, int, str]]:
    """``(overlap, position, sentence)`` for every sentence of ``text``."""
    sentences = split_sentences(text)
    wanted = {light_stem(t) for t in query_terms} if match == "stem" else set(query_terms)
    scored: list[tuple[float, int, str]] = []
    for position, sentence in enumerate(sentences):
        terms = _match_terms(sentence, match)
        overlap = len(terms & wanted) / max(len(wanted), 1)
        scored.append((overlap, position, sentence))
    return scored


def extractive_answer(query: str, evidence: Sequence[Evidence], match: MatchMode = "exact") -> str:
    """Answer from the top-ranked passage, in that passage's own word order.

    The retriever already ordered these passages. Spreading the answer over the
    top three passages by query-term overlap scored 0.4949 citation precision on
    SciFact against 0.625 when the writer stays inside the first passage, a
    paired difference of +0.114 (95 % CI +0.082 to +0.148) on the same 300
    questions, so the rank wins and the writer does not second-guess it. If the
    first passage shares no content term with the query, the answer falls back to
    the best sentence anywhere in the evidence.
    """
    terms = content_terms(query)
    if not terms or not evidence:
        return ""

    top = evidence[0]
    local = [s for s in _scored_sentences(terms, top.text, match) if s[0] > 0.0]
    if local:
        local.sort(key=lambda s: (-s[0], s[1]))
        chosen = sorted(local[:3], key=lambda s: s[1])
        return " ".join(f"{sentence} [{top.marker}]" for _, _, sentence in chosen)

    candidates: list[tuple[float, int, int, str]] = []
    for item in evidence[1:]:
        for overlap, position, sentence in _scored_sentences(terms, item.text, match):
            if overlap > 0.0:
                candidates.append((overlap, item.marker, position, sentence))
    if not candidates:
        return ""
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    best = candidates[0][0]
    chosen_fallback = [c for c in candidates if c[0] >= best * 0.5][:2]
    chosen_fallback.sort(key=lambda c: (c[1], c[2]))
    return " ".join(f"{sentence} [{marker}]" for _, marker, _, sentence in chosen_fallback)


def evidence_coverage(
    query: str, evidence: Sequence[Evidence], match: MatchMode = "exact"
) -> float:
    """Share of the query's content words that appear somewhere in the evidence.

    ``exact`` compares whole words, the measured default. ``stem`` compares
    stems, so a question about "reducing risks" is covered by a passage that
    says "reduces the risk"; on SciFact that answers more questions at lower
    citation precision (docs/EVALUATION.md section 8), so it is opt-in.
    """
    terms = _match_terms(query, match)
    if not terms:
        return 1.0
    found: set[str] = set()
    for item in evidence:
        found |= _match_terms(item.text, match)
    return len(terms & found) / len(terms)


class OllamaClient:
    """Minimal local-LLM client; ``None`` means "not available, use extractive"."""

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        timeout: float | None = None,
    ) -> None:
        from neuralsearch import settings as cfg

        # Defaults come from NEURALSEARCH_OLLAMA_MODEL / _HOST / _TIMEOUT_S, so
        # a container can reach an Ollama service by name (http://ollama:11434).
        self.model = model or cfg.value("NEURALSEARCH_OLLAMA_MODEL")
        self.host = (host or cfg.ollama_host()).rstrip("/")
        self.timeout = float(timeout or cfg.value("NEURALSEARCH_OLLAMA_TIMEOUT_S"))

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=2.0) as response:
                return response.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def complete(self, prompt: str, system: str | None = None) -> str | None:
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1},
        }
        if system:
            body["system"] = system
        payload = json.dumps(body).encode()
        request = urllib.request.Request(
            f"{self.host}/api/generate", data=payload, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return None
        text = str(body.get("response", "")).strip()
        return text or None

    def __call__(self, query: str, evidence: Sequence[Evidence]) -> str | None:
        # Rules go in the system message; passages arrive tagged as quoted data.
        return self.complete(build_prompt(query, evidence), system=SYSTEM_PROMPT)


class Answerer:
    """Retrieve, then answer from the evidence with citations."""

    def __init__(
        self,
        retrievers: Mapping[str, Retriever],
        texts: Mapping[str, str],
        llm: Callable[[str, Sequence[Evidence]], str | None] | None = None,
        max_passages: int = 6,
        max_chars: int = 6000,
        min_coverage: float = 0.5,
        min_faithfulness: float = 0.6,
        match: MatchMode = "exact",
    ) -> None:
        self.retrievers = dict(retrievers)
        # A reference, not a copy: documents added at run time must be quotable.
        self.texts = texts
        self.llm = llm
        self.max_passages = max_passages
        self.max_chars = max_chars
        # Below this share of query terms in the evidence, an answer would be
        # built from passages that do not discuss the question. Refuse instead.
        self.min_coverage = min_coverage
        # A model answer whose sentences are less backed than this by the
        # passages they cite is replaced by the extractive answer.
        self.min_faithfulness = min_faithfulness
        self.match: MatchMode = match

    def answer(self, query: str, mode: str | None = None, k: int = 20) -> Answer:
        mode = mode or ("hybrid" if "hybrid" in self.retrievers else next(iter(self.retrievers)))
        retriever = self.retrievers[mode]
        started = time.perf_counter()
        hits = retriever.search(query, k=max(k, self.max_passages))
        evidence = build_evidence(
            hits, self.texts, max_passages=self.max_passages, max_chars=self.max_chars
        )
        coverage = evidence_coverage(query, evidence, self.match)
        notes: list[str] = []

        if not evidence or coverage < self.min_coverage:
            note = (
                "retrieval returned no passage that shares a content term with the query"
                if not evidence
                else f"only {coverage:.0%} of query terms appear in the evidence "
                f"(minimum {self.min_coverage:.0%})"
            )
            notes = [note]
            if evidence and self.match == "exact":
                # Say when only word forms stand in the way ("reduce" vs "reduces"),
                # so a refusal near the line is not a mystery.
                stemmed = evidence_coverage(query, evidence, "stem")
                if stemmed >= self.min_coverage:
                    notes.append(
                        f"{stemmed:.0%} of query terms appear in some form (for example a "
                        "plural or another tense); NEURALSEARCH_ANSWER_MATCH=stem answers "
                        "such questions"
                    )
            return Answer(
                query=query,
                mode=mode,
                answer="No supporting evidence found in the corpus for this question.",
                method="none",
                evidence=evidence,
                coverage=coverage,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                notes=notes,
            )

        answer_text = ""
        method = "extractive"
        refusal = {"insufficient evidence", "insufficient evidence."}
        withheld = [item for item in evidence if item.suspicious]
        for item in withheld:
            notes.append(
                f"passage [{item.marker}] reads like instructions to a model "
                f"({item.suspicious[0]!r}); it was not sent to the model"
            )
        safe = [item for item in evidence if not item.suspicious]
        if self.llm is not None and safe:
            generated = self.llm(query, safe)
            if generated and generated.strip().lower() not in refusal:
                answer_text, model_cited = _validate_citations(
                    generated, {item.marker for item in safe}
                )
                check = faithfulness(answer_text, safe) if model_cited else None
                if not model_cited:
                    notes.append(
                        "the model answer cited no valid passage; extractive answer used instead"
                    )
                    answer_text = ""
                elif check is not None and check.score < self.min_faithfulness:
                    notes.append(
                        f"the model answer was {check.score:.0%} backed by the passages it "
                        f"cites (minimum {self.min_faithfulness:.0%}); extractive answer used "
                        "instead"
                    )
                    answer_text = ""
                else:
                    method = "ollama"
            elif generated:
                notes.append(
                    "the model reported insufficient evidence; extractive answer used instead"
                )

        if not answer_text:
            answer_text = extractive_answer(query, evidence, self.match)
            if not answer_text:
                answer_text = "No supporting evidence found in the corpus for this question."
                method = "none"
        cited = sorted({int(m) for m in _MARKER_RE.findall(answer_text)})
        checked = faithfulness(answer_text, evidence) if method != "none" else None

        return Answer(
            query=query,
            mode=mode,
            answer=answer_text,
            method=method,
            evidence=evidence,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            coverage=coverage,
            cited=cited,
            notes=notes,
            faithfulness=checked,
        )


def _validate_citations(text: str, supplied: set[int]) -> tuple[str, list[int]]:
    """Drop markers that point at passages we did not supply; keep the prose."""
    valid: list[int] = []

    def _replace(match: re.Match[str]) -> str:
        number = int(match.group(1))
        if number in supplied:
            valid.append(number)
            return f"[{number}]"
        return ""

    cleaned = _MARKER_RE.sub(_replace, text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned, sorted(set(valid))
