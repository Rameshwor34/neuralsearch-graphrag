"""Entity extraction: spaCy NER plus noun chunks, with a regex fallback.

GraphRAG needs entities that (a) recur across passages and (b) are specific
enough to bridge them. Named entities and noun chunks do that; every token does
not. spaCy's small English model is used when it is installed, otherwise a
capitalised-phrase extractor keeps the pipeline working (clearly marked in the
stats so the write-up can say which path ran).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from itertools import pairwise
from typing import Any

_STOP = frozenset(
    """a an the and or but if then than that this these those of to in on at by for with from as is
    are was were be been being it its their there here we you they he she i not no do does did
    can could may might should would will just also more most other some such only very which who
    whom what when where why how""".split()
)

_PUNCT_RE = re.compile(r"[^\w\s-]")
_SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z]{4,}")
_DIGIT_RE = re.compile(r"\d")
_CAP_PHRASE_RE = re.compile(r"\b(?:[A-Z][\w\-]*)(?:\s+(?:[A-Z][\w\-]*|[a-z]{1,2})){0,4}\b")


def normalise_entity(text: str, max_words: int = 6) -> str:
    """Lowercase, strip punctuation, collapse spaces and cap the word count."""
    cleaned = _PUNCT_RE.sub(" ", text.lower().replace("-", " "))
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    words = [word for word in cleaned.split() if word not in _STOP and len(word) > 1]
    return " ".join(words[:max_words])


_BACKENDS = ("auto", "spacy", "blank", "regex")


class EntityExtractor:
    """Extract entities from text, using spaCy when available.

    ``backend``:
    * ``auto`` — the spaCy model when installed, else ``spacy.blank``, else regex.
    * ``spacy`` — the same fallback chain as ``auto``, named explicitly.
    * ``blank`` — force ``spacy.blank("en")`` with a sentencizer (no NER).
    * ``regex`` — capitalised phrases and content-word bigrams only.
    """

    def __init__(
        self,
        backend: str = "auto",
        model: str = "en_core_web_sm",
        use_noun_chunks: bool = True,
        min_chars: int = 3,
        max_entities: int = 32,
    ) -> None:
        if backend not in _BACKENDS:
            raise ValueError(f"unknown extractor backend {backend!r}; choose from {_BACKENDS}")
        self.backend = backend
        self.model_name = model
        self.use_noun_chunks = use_noun_chunks
        self.min_chars = min_chars
        self.max_entities = max_entities
        self._nlp: Any = None
        self._loaded_backend = "regex"

    def _uses_spacy(self) -> bool:
        return self.backend != "regex"

    @property
    def nlp(self) -> Any:
        if self._nlp is None and self._uses_spacy():
            try:
                import spacy
            except ImportError:
                self._nlp = False  # type: ignore[assignment]
            else:
                if self.backend == "blank":
                    self._nlp = spacy.blank("en")
                    self._nlp.add_pipe("sentencizer")
                else:
                    try:
                        self._nlp = spacy.load(self.model_name, disable=["lemmatizer", "textcat"])
                    except OSError:
                        self._nlp = spacy.blank("en")
                        self._nlp.add_pipe("sentencizer")
                pipe_names = getattr(self._nlp, "pipe_names", [])
                self._loaded_backend = "spacy" if "ner" in pipe_names else "spacy-blank"
        return self._nlp

    @property
    def loaded_backend(self) -> str:
        if self._nlp is None and self._uses_spacy():
            _ = self.nlp
        return self._loaded_backend

    def extract(self, text: str) -> list[str]:
        """Return normalised entity strings, most specific first, de-duplicated.

        Sources are combined rather than switched: named entities and noun
        chunks when spaCy has them, capitalised phrases, and (only when the
        result is thin) content-word bigrams. The last source keeps the graph
        usable on a bare ``spacy.blank`` pipeline, which is what the container
        and CI have.
        """
        if not text:
            return []

        raw: list[str] = []
        nlp = self.nlp
        if nlp:
            doc = nlp(text[:5000])
            raw.extend(ent.text for ent in getattr(doc, "ents", []))
            if self.use_noun_chunks:
                try:
                    raw.extend(chunk.text for chunk in doc.noun_chunks)
                except (ValueError, AttributeError):  # blank pipeline: no parser
                    pass

        raw.extend(self._capitalised_phrases(text))
        entities = self._clean(raw)
        if len(entities) < 5:
            entities = self._clean([*entities, *self._keyword_phrases(text)])
        return entities[: self.max_entities]

    def _clean(self, raw_entities: Iterable[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for raw in raw_entities:
            entity = normalise_entity(raw)
            if len(entity) < self.min_chars or entity in seen or entity.isdigit():
                continue
            # Require one real word: drops table noise such as "1996 has" or
            # "a1c ha 8160" that a parser without NER happily calls a noun chunk.
            if not _WORD_RE.search(entity):
                continue
            if len(_DIGIT_RE.findall(entity)) > len(entity) * 0.4:
                continue
            seen.add(entity)
            out.append(entity)
        return out

    def _capitalised_phrases(self, text: str) -> list[str]:
        return [match.group(0) for match in _CAP_PHRASE_RE.finditer(text)]

    def _keyword_phrases(self, text: str) -> list[str]:
        """Content-word bigrams per sentence, then single words."""
        phrases: list[str] = []
        for sentence in re.split(r"[.!?;]", text):
            words = [
                word
                for word in re.findall(r"[a-z0-9]+", sentence.lower())
                if word not in _STOP and len(word) >= 3
            ]
            phrases.extend(f"{a} {b}" for a, b in pairwise(words))
            phrases.extend(words)
        return phrases

    def extract_batch(self, texts: Sequence[str], progress: bool = True) -> list[list[str]]:
        iterator: Iterable[str] = texts
        if progress:
            from tqdm import tqdm

            iterator = tqdm(texts, desc="entities", unit="doc", leave=False)
        return [self.extract(text) for text in iterator]

    def stats(self) -> dict[str, object]:
        return {
            "extractor": self.loaded_backend,
            "model": self.model_name,
            "noun_chunks": self.use_noun_chunks,
        }


def entity_counts(entity_lists: Iterable[Sequence[str]]) -> Counter[str]:
    """Document frequency of each entity across the collection."""
    counts: Counter[str] = Counter()
    for entities in entity_lists:
        counts.update(set(entities))
    return counts
