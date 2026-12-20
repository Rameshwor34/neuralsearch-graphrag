"""Typed Python client for the NeuralSearch HTTP API.

A thin wrapper over :mod:`httpx` so applications can call the service without
reconstructing URLs, headers and error handling. Install the ``api`` extra
(which pulls in ``httpx``) to use it::

    python -m pip install -e ".[api]"

    from neuralsearch.client import NeuralSearchClient

    client = NeuralSearchClient("http://127.0.0.1:8000", api_key="change-me")
    result = client.search("does aspirin reduce the risk of heart attack", mode="hybrid", k=5)
    answer = client.answer("does aspirin reduce the risk of heart attack", mode="hybrid")
    client.add_documents([{"id": "d1", "text": "..."}])

Every method raises :class:`NeuralSearchError` on non-2xx responses, carrying
the server's ``detail`` and the ``X-Request-ID`` so a support ticket can quote
it. ``/`` and the ``/health`` probes are unauthenticated; everything else sends
``X-API-Key`` when ``api_key`` is set.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote

try:
    import httpx
except ImportError as exc:  # pragma: no cover - httpx comes with the api extra
    raise ImportError(
        "the NeuralSearch client needs httpx; install the api extra: pip install -e '.[api]'"
    ) from exc

DEFAULT_BASE_URL = "http://127.0.0.1:8000"


class NeuralSearchError(Exception):
    """An API call failed.

    Attributes:
        status_code: the HTTP status code
        detail: the server's error message
        request_id: the ``X-Request-ID`` from the response, if any
    """

    def __init__(self, status_code: int, detail: str, request_id: str | None = None) -> None:
        self.status_code = status_code
        self.detail = detail
        self.request_id = request_id
        message = f"HTTP {status_code}: {detail}"
        if request_id:
            message += f" (request_id={request_id})"
        super().__init__(message)

    def __str__(self) -> str:
        return super().__str__()


class NeuralSearchClient:
    """Synchronous client for the NeuralSearch API."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        api_key: str | None = None,
        timeout: float = 30.0,
        request_id: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)
        self._default_request_id = request_id

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        if self._default_request_id:
            headers["X-Request-ID"] = self._default_request_id
        if extra:
            headers.update(extra)
        return headers

    @staticmethod
    def _error(response: Any) -> NeuralSearchError:
        detail = response.text
        request_id = response.headers.get("x-request-id")
        try:
            payload = response.json()
            detail = payload.get("detail", detail)
            request_id = request_id or payload.get("request_id")
        except (ValueError, KeyError):
            pass
        return NeuralSearchError(response.status_code, detail, request_id)

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        response = self._client.request(
            method, path, json=json, params=params, headers=self._headers()
        )
        if response.status_code >= 400:
            raise self._error(response)
        if response.headers.get("content-type", "").startswith("text/plain"):
            return {"text": response.text}
        return response.json()

    # ------------------------------------------------------------------ search
    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        k: int = 10,
        offset: int = 0,
        filters: dict[str, Any] | None = None,
        highlights: bool = True,
        collection: str = "default",
    ) -> dict[str, Any]:
        """Ranked passages for ``query`` in ``mode`` (see ``GET /modes``)."""
        return self._request(
            "POST",
            "/search",
            json={
                "query": query,
                "mode": mode,
                "k": k,
                "offset": offset,
                "filters": filters,
                "highlights": highlights,
                "collection": collection,
            },
        )

    def search_batch(
        self,
        queries: list[dict[str, Any]],
        *,
        collection: str = "default",
    ) -> dict[str, Any]:
        """Run several searches concurrently; ``queries`` holds search JSON items."""
        return self._request(
            "POST",
            "/search/batch",
            json={"queries": queries, "collection": collection},
        )

    def answer(
        self,
        query: str,
        *,
        mode: str | None = None,
        k: int = 20,
        collection: str = "default",
    ) -> dict[str, Any]:
        """Retrieval plus a cited answer with ``[n]`` citations."""
        return self._request(
            "POST",
            "/answer",
            json={"query": query, "mode": mode, "k": k, "collection": collection},
        )

    def answer_stream(
        self,
        query: str,
        *,
        mode: str | None = None,
        k: int = 20,
        collection: str = "default",
    ) -> Iterator[dict[str, Any] | str]:
        """Yield the SSE answer events (metadata dict, text chunks, then ends)."""
        payload = {"query": query, "mode": mode, "k": k, "collection": collection}
        with self._client.stream(
            "POST", "/answer/stream", json=payload, headers=self._headers()
        ) as response:
            if response.status_code >= 400:
                response.read()
                raise self._error(response)
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                if data.startswith("{"):
                    yield json.loads(data)
                else:
                    yield data

    # ----------------------------------------------------------- conversations
    def conversation_answer(
        self,
        session_id: str,
        query: str,
        *,
        mode: str | None = None,
        k: int = 20,
        collection: str = "default",
    ) -> dict[str, Any]:
        """Answer inside a stateful conversation session."""
        return self._request(
            "POST",
            "/conversation/answer",
            json={
                "session_id": session_id,
                "query": query,
                "mode": mode,
                "k": k,
                "collection": collection,
            },
        )

    def conversation_history(
        self, session_id: str, *, collection: str = "default"
    ) -> dict[str, Any]:
        """The recent turns of a conversation session."""
        return self._request(
            "GET",
            f"/conversation/{quote(session_id, safe='')}/history",
            params={"collection": collection},
        )

    def delete_conversation(
        self, session_id: str, *, collection: str = "default"
    ) -> dict[str, Any]:
        """Delete a conversation session."""
        return self._request(
            "DELETE",
            f"/conversation/{quote(session_id, safe='')}",
            params={"collection": collection},
        )

    def compare(
        self,
        query: str,
        *,
        k: int = 5,
        modes: list[str] | None = None,
        collection: str = "default",
    ) -> dict[str, Any]:
        """The same query through several modes at once (the demo UI view)."""
        return self._request(
            "POST",
            "/compare",
            json={"query": query, "k": k, "modes": modes, "collection": collection},
        )

    # ----------------------------------------------------------------- explain
    def explain(
        self,
        query: str,
        *,
        doc_id: str | None = None,
        k: int = 10,
        collection: str = "default",
    ) -> dict[str, Any]:
        """Score breakdown for one document across modes, plus a graph path."""
        params: dict[str, Any] = {"query": query, "k": k, "collection": collection}
        if doc_id is not None:
            params["doc_id"] = doc_id
        return self._request("GET", "/explain", params=params)

    # ------------------------------------------------------------- communities
    def communities(self, *, limit: int = 10, collection: str = "default") -> dict[str, Any]:
        """Louvain communities of the entity graph with summaries."""
        return self._request(
            "GET", "/communities", params={"limit": limit, "collection": collection}
        )

    # ------------------------------------------------------------- collections
    def collections(self) -> dict[str, Any]:
        """The collections this key may use, with build state and size."""
        return self._request("GET", "/collections")

    def modes(self, collection: str = "default") -> dict[str, Any]:
        """The modes the service knows and the ones loaded for ``collection``."""
        return self._request("GET", "/modes", params={"collection": collection})

    # ------------------------------------------------------------- documents
    def add_documents(
        self,
        documents: list[dict[str, Any]],
        *,
        collection: str = "default",
    ) -> dict[str, Any]:
        """Add documents, or replace those whose id already exists (needs a write key)."""
        return self._request(
            "POST",
            "/documents",
            json={"documents": documents, "collection": collection},
        )

    def get_document(self, doc_id: str, *, collection: str = "default") -> dict[str, Any] | None:
        """A document's passages and metadata."""
        return self._request("GET", f"/documents/{doc_id}", params={"collection": collection})

    def delete_document(self, doc_id: str, *, collection: str = "default") -> dict[str, Any]:
        """Delete a document and all its passages (needs a write key)."""
        return self._request("DELETE", f"/documents/{doc_id}", params={"collection": collection})

    # ------------------------------------------------------------------- health
    def health(self) -> dict[str, Any]:
        """Build state, counters and loaded modes."""
        return self._request("GET", "/health")

    def live(self) -> dict[str, str]:
        """Liveness: the process answers."""
        return self._request("GET", "/health/live")

    def ready(self) -> dict[str, Any]:
        """Readiness: 200 once every index is built."""
        return self._request("GET", "/health/ready")

    def metrics(self) -> str:
        """Prometheus text exposition."""
        response = self._client.get("/metrics", headers=self._headers())
        if response.status_code >= 400:
            raise self._error(response)
        return response.text

    # ------------------------------------------------------------------- misc
    def root(self) -> str:
        """The demo UI HTML."""
        response = self._client.get("/")
        if response.status_code >= 400:
            raise self._error(response)
        return response.text

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> NeuralSearchClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
