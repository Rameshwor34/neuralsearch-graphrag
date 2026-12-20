"""HyDE: Hypothetical Document Embeddings for retrieval.

HyDE (paper: "Precise Zero-Shot Dense Retrieval without Relevance Labels")
improves recall when the question and the relevant document use different
vocabulary. Instead of embedding the question directly, HyDE:

1. Asks a model to write a hypothetical answer to the question.
2. Embeds that hypothetical answer.
3. Retrieves documents nearest to the hypothetical answer embedding.

When no model is available it falls back to the question itself, so HyDE is a
strict superset of plain dense retrieval.

The retriever wraps any :class:`neuralsearch.dense.retriever.DenseRetriever`
and re-encodes queries through the hypothetical answer. It keeps the same
:class:`neuralsearch.retrieval.Retriever` protocol so it plugs into the
benchmark, the API and the hybrid fuser unchanged.

Examples::

    from neuralsearch.dense.hyde import HyDERetriever
    from neuralsearch.rag.answer import OllamaClient

    dense = DenseRetriever(encoder, corpus_ids, vectors)
    hyde = HyDERetriever(dense, OllamaClient(model="llama3.2"))
    hits = hyde.search("which drug treats the disease that X causes?", k=10)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from neuralsearch.dense.retriever import DenseRetriever

_HYDE_PROMPT = (
    "Write a short paragraph that would answer this question. "
    "Only include facts; do not say you cannot answer. Question: {question}\nAnswer:"
)


class HyDERetriever:
    """Dense retrieval over a hypothetical answer instead of the raw question."""

    name = "hyde"

    def __init__(
        self,
        base: DenseRetriever,
        generate: Callable[[str], str | None] | None = None,
        prompt_template: str = _HYDE_PROMPT,
        label: str | None = None,
    ) -> None:
        self.base = base
        self.generate = generate
        self.prompt_template = prompt_template
        if label:
            self.name = label

    def _hypothetical(self, question: str) -> str:
        if self.generate is None:
            return question
        try:
            text = self.generate(self.prompt_template.format(question=question))
        except Exception:
            return question
        if not text:
            return question
        return text

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        hypothetical = self._hypothetical(query)
        return self.base.search(hypothetical, k=k)

    def search_vector(self, vector: np.ndarray, k: int = 100) -> list[tuple[str, float]]:
        """Search with a precomputed query vector (passes through to base)."""
        return self.base.search_vector(vector, k=k)

    def stats(self) -> dict[str, Any]:
        stats = dict(self.base.stats())
        stats["backend"] = f"hyde+{stats.get('backend', 'dense')}"
        stats["hyde"] = self.generate is not None
        return stats


class HyDEAnswerer:
    """Answer a question using HyDE retrieval plus the standard answerer.

    Useful when the answerer itself should see the HyDE-retrieved passages
    rather than the question-matched ones.
    """

    def __init__(
        self,
        answerer: Any,
        hyde: HyDERetriever,
        label: str = "hyde-answer",
    ) -> None:
        self.answerer = answerer
        self.hyde = hyde
        self.label = label

    def answer(self, question: str, mode: str | None = None, k: int = 20) -> Any:
        # Copy the Answerer with this mode routed through HyDE instead of
        # mutating the shared retrievers dict, so concurrent requests cannot
        # observe a half-swapped mapping.
        from neuralsearch.rag.answer import Answerer

        source = self.answerer
        retrievers = source.retrievers
        chosen = mode or ("hybrid" if "hybrid" in retrievers else next(iter(retrievers)))
        wrapped = Answerer(
            retrievers={**retrievers, chosen: self.hyde},
            texts=source.texts,
            llm=source.llm,
            max_passages=source.max_passages,
            max_chars=source.max_chars,
            min_coverage=source.min_coverage,
            min_faithfulness=source.min_faithfulness,
            match=source.match,
        )
        return wrapped.answer(question, mode=chosen, k=k)

    def stats(self) -> dict[str, Any]:
        return {"backend": f"hyde-answer+{self.hyde.name}"}
