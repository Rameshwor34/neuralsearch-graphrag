"""The service layer behind the HTTP endpoints.

Kept free of FastAPI so the same object backs the API, the tests and the demo
notebook. ``SearchService`` owns a dict of named retrievers plus optional graph
and reranker references for explanations.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import Any

from neuralsearch import settings as cfg
from neuralsearch.api.observability import Histogram
from neuralsearch.api.store import DocumentError, LiveIndex, NewDocument, VisibleRetriever
from neuralsearch.rag.answer import Answer, Answerer, OllamaClient
from neuralsearch.retrieval import Retriever

MODES = ("bm25", "dense", "hybrid", "rerank", "graph")

logger = logging.getLogger("neuralsearch.service")


class SearchService:
    """Synchronous search over several modes with per-mode counters."""

    def __init__(
        self,
        corpus_ids: list[str],
        texts: Mapping[str, str],
        retrievers: Mapping[str, Retriever],
        graph: object | None = None,
        llm: str | None = None,
        corpus_name: str = "",
        live: LiveIndex | None = None,
        disabled_modes: Mapping[str, str] | None = None,
    ) -> None:
        self.corpus_name = corpus_name
        # Modes that failed to load, with the reason: shown in /health and as
        # neuralsearch_mode_up 0, so a degraded service is visible, not silent.
        self.disabled_modes = dict(disabled_modes or {})
        self._search_seconds = Histogram()
        self._answer_seconds = Histogram()
        self.live = live
        if live is not None:
            # Share the live collection so added documents are searchable,
            # quotable and counted, and wrap every mode so a search never
            # overlaps a change or returns a deleted passage.
            self.corpus_ids = live.corpus_ids
            self.texts = live.texts
            self.retrievers: dict[str, Any] = {
                name: VisibleRetriever(retriever, live) for name, retriever in retrievers.items()
            }
            live.on_change = self._changed
        else:
            self.corpus_ids = list(corpus_ids)
            self.texts = dict(texts)
            self.retrievers = dict(retrievers)
        self.graph = graph
        self._lock = threading.Lock()
        self._counts: Counter[str] = Counter()
        self._latency_ms: defaultdict[str, float] = defaultdict(float)
        self._errors: Counter[str] = Counter()
        self.started_at = time.time()
        self._communities: list[dict[str, Any]] | None = None
        # Optional local generator: NEURALSEARCH_LLM=ollama turns on grounded
        # prose; without it answers stay extractive and deterministic.
        choice = (llm if llm is not None else cfg.value("NEURALSEARCH_LLM")).lower()
        self.llm_name = "ollama" if choice == "ollama" else "none"
        self._answerer = Answerer(
            self.retrievers,
            self.texts,
            llm=OllamaClient() if self.llm_name == "ollama" else None,
        )

    # ------------------------------------------------------------------ search
    @property
    def modes(self) -> list[str]:
        return sorted(self.retrievers)

    def _retriever(self, mode: str) -> Retriever:
        if mode not in self.retrievers:
            if mode in self.disabled_modes:
                raise KeyError(
                    f"mode {mode!r} is off because it failed to load "
                    f"({self.disabled_modes[mode]}); available: {self.modes}"
                )
            raise KeyError(f"mode {mode!r} is not loaded; available: {self.modes}")
        return self.retrievers[mode]

    def search(self, query: str, mode: str = "hybrid", k: int = 10) -> dict[str, Any]:
        retriever = self._retriever(mode)
        start = time.perf_counter()
        try:
            hits = retriever.search(query, k=k)
        except Exception as exc:
            with self._lock:
                self._errors[mode] += 1
            # One line with the mode here; the trace is logged once, by the
            # request middleware, under the same request id.
            logger.error(
                "search failed",
                extra={"fields": {"mode": mode, "k": k, "error_type": type(exc).__name__}},
            )
            raise
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        with self._lock:
            self._counts["requests"] += 1
            self._counts[f"mode:{mode}"] += 1
            self._latency_ms[mode] += elapsed_ms
        self._search_seconds.observe(mode, elapsed_ms / 1000.0)

        return {
            "query": query,
            "mode": mode,
            "k": k,
            "latency_ms": round(elapsed_ms, 3),
            "results": [
                {
                    "rank": rank,
                    "doc_id": doc_id,
                    "score": round(float(score), 6),
                    "text": self.texts.get(doc_id, "")[:600],
                }
                for rank, (doc_id, score) in enumerate(hits, start=1)
            ],
        }

    def compare(self, query: str, k: int = 5, modes: list[str] | None = None) -> dict[str, Any]:
        """Run several modes on one query for the side-by-side demo view."""
        chosen = modes or self.modes
        unknown = [mode for mode in chosen if mode not in self.retrievers]
        if unknown:
            loaded = ", ".join(self.modes)
            raise KeyError(f"unknown or unloaded mode(s): {', '.join(unknown)}; loaded: {loaded}")
        out: dict[str, Any] = {"query": query, "modes": {}}
        for mode in chosen:
            out["modes"][mode] = self.search(query, mode=mode, k=k)
        return out

    # ----------------------------------------------------------------- explain
    def explain(self, query: str, doc_id: str | None = None, k: int = 10) -> dict[str, Any]:
        """Score breakdown for one document across modes, plus a graph path."""
        scores: dict[str, Any] = {}
        for mode in self.modes:
            retriever = self.retrievers[mode]
            try:
                hits = retriever.search(query, k=max(k, 50))
            except Exception:
                continue
            rank = next((i for i, (d, _) in enumerate(hits, 1) if d == doc_id), None)
            scores[mode] = {
                "rank": rank,
                "score": next((float(s) for d, s in hits if d == doc_id), None),
            }
            if doc_id is None and hits:
                doc_id = hits[0][0]

        payload: dict[str, Any] = {
            "query": query,
            "doc_id": doc_id,
            "document": self.texts.get(doc_id or "", "")[:1000],
            "scores": scores,
        }

        graph_retriever = self.retrievers.get("graph")
        if graph_retriever is not None and hasattr(graph_retriever, "explain") and doc_id:
            try:
                payload["graph"] = graph_retriever.explain(query, doc_id)
            except Exception as exc:  # explanation is best effort
                payload["graph"] = {"error": str(exc)}
        return payload

    # ------------------------------------------------------------------ answer
    def answer(self, query: str, mode: str | None = None, k: int = 20) -> dict[str, Any]:
        """Retrieval plus a cited answer (extractive, or local LLM when enabled)."""
        chosen = mode or ("graph" if "graph" in self.retrievers else "hybrid")
        self._retriever(chosen)  # fail with KeyError for an unknown mode
        started = time.perf_counter()
        try:
            result: Answer = self._answerer.answer(query, mode=chosen, k=k)
        except Exception as exc:
            with self._lock:
                self._errors[chosen] += 1
            # One line with the mode here; the trace is logged once, by the
            # request middleware, under the same request id.
            logger.error(
                "answer failed",
                extra={"fields": {"mode": chosen, "k": k, "error_type": type(exc).__name__}},
            )
            raise
        seconds = time.perf_counter() - started
        with self._lock:
            self._counts["answers"] += 1
            self._counts[f"mode:{chosen}"] += 1
            self._latency_ms[chosen] += seconds * 1000.0
        self._answer_seconds.observe(chosen, seconds)
        return result.as_dict()

    def communities(self, limit: int = 10) -> list[dict[str, Any]]:
        """Louvain communities of the entity graph with summaries (cached)."""
        if self.graph is None:
            raise KeyError("graph mode is not loaded")
        # Lock order is always the live index first, then the counters lock:
        # a document change holds the first and then takes the second.
        guard = self.live.lock.read() if self.live is not None else contextlib.nullcontext()
        with guard, self._lock:
            if self._communities is None:
                from neuralsearch.graph.communities import (
                    community_summaries,
                    detect_communities,
                )

                groups = detect_communities(self.graph)  # type: ignore[arg-type]
                self._communities = community_summaries(self.graph, groups, max_communities=20)  # type: ignore[arg-type]
            return self._communities[:limit]

    # --------------------------------------------------------------- documents
    def _live(self) -> LiveIndex:
        if self.live is None:
            raise DocumentError("this service was started without document updates")
        return self.live

    def _changed(self) -> None:
        with self._lock:
            self._communities = None
            self._counts["document_changes"] += 1

    def add_documents(self, documents: list[NewDocument]) -> dict[str, Any]:
        return self._live().add(documents)

    def delete_document(self, doc_id: str) -> int:
        return self._live().delete(doc_id)

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        return self._live().document(doc_id)

    # ----------------------------------------------------------------- metrics
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "uptime_s": round(time.time() - self.started_at, 1),
                "counts": dict(self._counts),
                "errors": dict(self._errors),
                "mean_latency_ms": {
                    mode: round(self._latency_ms[mode] / max(self._counts[f"mode:{mode}"], 1), 3)
                    for mode in self._latency_ms
                },
                "corpus": self.corpus_name,
                "documents": len(self.corpus_ids),
                "modes": self.modes,
                "disabled_modes": dict(self.disabled_modes),
                "writable": self.live is not None,
            }

    def prometheus(self) -> str:
        """Prometheus text exposition (counters and a summary of latency)."""
        snapshot = self.snapshot()
        lines = [
            "# HELP neuralsearch_requests_total Search requests served.",
            "# TYPE neuralsearch_requests_total counter",
            f"neuralsearch_requests_total {snapshot['counts'].get('requests', 0)}",
            "# HELP neuralsearch_requests_by_mode_total Requests per mode.",
            "# TYPE neuralsearch_requests_by_mode_total counter",
        ]
        for mode in self.modes:
            key = f"mode:{mode}"
            count = snapshot["counts"].get(key, 0)
            lines.append(f'neuralsearch_requests_by_mode_total{{mode="{mode}"}} {count}')
        lines += [
            "# HELP neuralsearch_errors_total Failed requests.",
            "# TYPE neuralsearch_errors_total counter",
            f"neuralsearch_errors_total {sum(snapshot['errors'].values())}",
            "# HELP neuralsearch_mean_latency_ms Mean latency per mode.",
            "# TYPE neuralsearch_mean_latency_ms gauge",
        ]
        for mode, value in snapshot["mean_latency_ms"].items():
            lines.append(f'neuralsearch_mean_latency_ms{{mode="{mode}"}} {value}')
        lines += [
            "# HELP neuralsearch_errors_by_mode_total Failed searches and answers per mode.",
            "# TYPE neuralsearch_errors_by_mode_total counter",
        ]
        for mode in self.modes:
            lines.append(
                f'neuralsearch_errors_by_mode_total{{mode="{mode}"}} '
                f"{snapshot['errors'].get(mode, 0)}"
            )
        lines += [
            "# HELP neuralsearch_mode_up 1 when a mode is loaded, 0 when it failed or is off.",
            "# TYPE neuralsearch_mode_up gauge",
        ]
        for mode in sorted(set(MODES) | set(self.modes)):
            lines.append(f'neuralsearch_mode_up{{mode="{mode}"}} {int(mode in self.retrievers)}')
        lines += self._search_seconds.render(
            "neuralsearch_search_duration_seconds", "Search latency per mode.", "mode"
        )
        lines += self._answer_seconds.render(
            "neuralsearch_answer_duration_seconds", "Answer latency per mode.", "mode"
        )
        lines += [
            "# HELP neuralsearch_documents Passages in the collection.",
            "# TYPE neuralsearch_documents gauge",
            f"neuralsearch_documents {snapshot['documents']}",
            "# HELP neuralsearch_document_changes_total Document adds and deletes applied.",
            "# TYPE neuralsearch_document_changes_total counter",
            f"neuralsearch_document_changes_total {snapshot['counts'].get('document_changes', 0)}",
        ]
        return "\n".join(lines) + "\n"
