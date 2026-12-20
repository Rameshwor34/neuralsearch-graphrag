"""Tests for the typed Python API client against mocked HTTP responses."""

from __future__ import annotations

import json

import httpx
import pytest

from neuralsearch.client import NeuralSearchClient, NeuralSearchError


def _client(handler, **kwargs) -> NeuralSearchClient:
    client = NeuralSearchClient("http://test", api_key="secret", **kwargs)
    client._client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    return client


def test_search_batch_sends_collection_and_parses() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"collection": "default", "results": [{"query": "q"}]})

    client = _client(handler, request_id="req-default")
    body = client.search_batch([{"query": "aspirin", "mode": "bm25", "k": 2}], collection="default")
    assert body["results"][0]["query"] == "q"
    request = seen[0]
    assert request.method == "POST"
    assert request.url.path == "/search/batch"
    assert request.headers["x-api-key"] == "secret"
    assert request.headers["x-request-id"] == "req-default"
    assert json.loads(request.content) == {
        "queries": [{"query": "aspirin", "mode": "bm25", "k": 2}],
        "collection": "default",
    }


def test_conversation_methods_hit_routes() -> None:
    seen: list[tuple[str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        query = {k: v for k, v in request.url.params.items()}
        seen.append((request.method, request.url.path, query))
        if request.method == "DELETE":
            return httpx.Response(200, json={"deleted": "s1"})
        if request.url.path.endswith("/history"):
            return httpx.Response(200, json={"session_id": "s1", "turns": []})
        return httpx.Response(200, json={"session_id": "s1", "turn_index": 0, "answer": "a [1]"})

    client = _client(handler)
    answer = client.conversation_answer("s1", "q", mode="hybrid", k=3)
    assert answer["answer"] == "a [1]"
    history = client.conversation_history("s1")
    assert history["turns"] == []
    deleted = client.delete_conversation("s1")
    assert deleted["deleted"] == "s1"
    assert seen == [
        ("POST", "/conversation/answer", {}),
        ("GET", "/conversation/s1/history", {"collection": "default"}),
        ("DELETE", "/conversation/s1", {"collection": "default"}),
    ]


def test_error_carries_detail_and_request_id() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"detail": "mode 'nope' is not loaded"},
            headers={"x-request-id": "server-req-9"},
        )

    client = _client(handler)
    with pytest.raises(NeuralSearchError) as caught:
        client.search("q", mode="nope")
    error = caught.value
    assert error.status_code == 400
    assert error.detail == "mode 'nope' is not loaded"
    assert error.request_id == "server-req-9"
    assert "server-req-9" in str(error)


def test_answer_stream_yields_metadata_chunks_and_stops_at_done() -> None:
    body = (
        'data: {"__meta__": {"method": "extractive"}}\n\n'
        "data: aspirin reduces\n\n"
        "data: [DONE]\n\n"
        "data: trailing ignored\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/answer/stream"
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    client = _client(handler)
    events = list(client.answer_stream("aspirin", mode="bm25"))
    assert events == [{"__meta__": {"method": "extractive"}}, "aspirin reduces"]


def test_answer_stream_raises_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"detail": "unknown mode"})

    client = _client(handler)
    with pytest.raises(NeuralSearchError) as caught:
        list(client.answer_stream("q", mode="nope"))
    assert caught.value.status_code == 400
    assert caught.value.detail == "unknown mode"


def test_metrics_and_root_return_text() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(200, text="neuralsearch_requests_total 3\n")
        return httpx.Response(200, text="<html>NeuralSearch</html>")

    client = _client(handler)
    assert "neuralsearch_requests_total 3" in client.metrics()
    assert "NeuralSearch" in client.root()
