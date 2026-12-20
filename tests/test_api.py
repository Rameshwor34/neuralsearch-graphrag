"""API tests with a stub retriever: no models, no data, no network."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from neuralsearch.api.main import create_app
from neuralsearch.api.service import SearchService

CORPUS = {
    "d1": "aspirin reduces the risk of heart attack",
    "d2": "statins lower cholesterol",
}


class StubRetriever:
    def __init__(self, name: str, ranking):
        self.name = name
        self.ranking = ranking
        self.calls = 0

    def search(self, query: str, k: int = 100):
        self.calls += 1
        return self.ranking[:k]

    def stats(self):
        return {"backend": self.name}


@pytest.fixture()
def client():
    service = SearchService(
        corpus_ids=list(CORPUS),
        texts=CORPUS,
        retrievers={
            "bm25": StubRetriever("bm25", [("d1", 2.0), ("d2", 1.0)]),
            "dense": StubRetriever("dense", [("d2", 0.9), ("d1", 0.1)]),
            "hybrid": StubRetriever("hybrid", [("d1", 0.03), ("d2", 0.02)]),
        },
    )
    return TestClient(create_app(service=service, bootstrap=False))


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents"] == 2


def test_search_returns_ranked_hits(client):
    response = client.post("/search", json={"query": "aspirin", "mode": "bm25", "k": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["results"][0]["doc_id"] == "d1"
    assert body["results"][0]["rank"] == 1
    assert body["latency_ms"] >= 0


def test_search_unknown_mode_is_400(client):
    response = client.post("/search", json={"query": "q", "mode": "nope"})
    assert response.status_code == 400


def test_validation_rejects_empty_query(client):
    assert client.post("/search", json={"query": "", "mode": "bm25"}).status_code == 422


def test_batch_search_returns_results_for_each_query(client):
    body = client.post(
        "/search/batch",
        json={
            "collection": "default",
            "queries": [
                {"query": "aspirin", "mode": "bm25", "k": 2},
                {"query": "cholesterol", "mode": "dense", "k": 1},
            ],
        },
    ).json()
    assert body["collection"] == "default"
    assert [r["results"][0]["doc_id"] for r in body["results"]] == ["d1", "d2"]
    assert all(r["latency_ms"] >= 0 for r in body["results"])


def test_batch_search_unknown_mode_is_400(client):
    response = client.post(
        "/search/batch",
        json={"collection": "default", "queries": [{"query": "q", "mode": "nope"}]},
    )
    assert response.status_code == 400


def test_batch_search_rejects_empty_query(client):
    assert (
        client.post(
            "/search/batch",
            json={"collection": "default", "queries": [{"query": ""}]},
        ).status_code
        == 422
    )


def test_compare_runs_all_modes(client):
    body = client.post("/compare", json={"query": "aspirin", "k": 2}).json()
    assert set(body["modes"]) == {"bm25", "dense", "hybrid"}


def test_explain_reports_scores(client):
    body = client.get("/explain", params={"query": "aspirin", "doc_id": "d2"}).json()
    assert body["doc_id"] == "d2"
    assert body["scores"]["bm25"]["rank"] == 2
    assert body["scores"]["dense"]["rank"] == 1


def test_metrics_prometheus_text(client):
    client.post("/search", json={"query": "x", "mode": "bm25"})
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "neuralsearch_requests_total 1" in response.text
    assert 'mode="bm25"' in response.text


def test_index_page_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "NeuralSearch" in response.text


def test_answer_endpoint_returns_citations(client):
    response = client.post("/answer", json={"query": "aspirin heart attack", "mode": "bm25"})
    assert response.status_code == 200
    body = response.json()
    assert body["method"] == "extractive"
    assert body["evidence"][0]["doc_id"] == "d1"
    assert body["cited"] == [1]
    assert body["insufficient_evidence"] is False


def test_answer_endpoint_unknown_mode_is_400(client):
    response = client.post("/answer", json={"query": "aspirin", "mode": "nope"})
    assert response.status_code == 400


def test_communities_without_graph_is_503(client):
    assert client.get("/communities").status_code == 503


def _sse_events(text: str) -> list[str]:
    events: list[str] = []
    for block in text.strip().split("\n\n"):
        lines = [line[5:].lstrip() for line in block.splitlines() if line.startswith("data:")]
        if lines:
            events.append("\n".join(lines))
    return events


def test_answer_stream_sends_metadata_chunks_and_done(client):
    response = client.post("/answer/stream", json={"query": "aspirin heart attack", "mode": "bm25"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(response.text)
    meta = json.loads(events[0])["__meta__"]
    assert meta["method"] == "extractive"
    assert meta["cited"] == [1]
    assert meta["insufficient"] is False
    assert events[-1] == "[DONE]"
    streamed = "".join(events[1:-1])
    assert "aspirin" in streamed.lower()
    assert "[1]" in streamed


def test_answer_stream_unknown_mode_is_400(client):
    response = client.post("/answer/stream", json={"query": "aspirin", "mode": "nope"})
    assert response.status_code == 400


def test_answer_stream_frames_multiline_answer_as_valid_sse() -> None:
    from neuralsearch.rag.answer import Answer

    class LineAnswerer:
        def answer(self, query: str, mode: str | None = None, k: int = 20) -> Answer:
            return Answer(
                query=query,
                mode=mode or "bm25",
                answer="line one\nline two",
                method="extractive",
                coverage=1.0,
                cited=[],
            )

    service = SearchService(
        corpus_ids=list(CORPUS),
        texts=CORPUS,
        retrievers={"bm25": StubRetriever("bm25", [("d1", 1.0)])},
    )
    service._answerer = LineAnswerer()  # type: ignore[assignment]
    api = TestClient(create_app(service=service, bootstrap=False))
    response = api.post("/answer/stream", json={"query": "aspirin", "mode": "bm25"})
    assert response.status_code == 200
    events = _sse_events(response.text)
    assert events[-1] == "[DONE]"
    assert "".join(events[1:-1]) == "line one\nline two"


def test_conversation_answer_history_and_delete(client):
    first = client.post(
        "/conversation/answer",
        json={"session_id": "s1", "query": "aspirin heart attack", "mode": "bm25"},
    )
    assert first.status_code == 200
    assert first.json()["turn_index"] == 0
    second = client.post(
        "/conversation/answer",
        json={"session_id": "s1", "query": "aspirin heart attack", "mode": "bm25"},
    )
    assert second.status_code == 200
    assert second.json()["turn_index"] == 1
    history = client.get("/conversation/s1/history")
    assert history.status_code == 200
    assert [t["turn_index"] for t in history.json()["turns"]] == [0, 1]
    assert client.get("/conversation/missing/history").status_code == 404
    assert client.delete("/conversation/s1").status_code == 200
    assert client.delete("/conversation/s1").status_code == 404


def test_conversation_answer_unknown_mode_is_400(client):
    response = client.post(
        "/conversation/answer",
        json={"session_id": "s1", "query": "aspirin", "mode": "nope"},
    )
    assert response.status_code == 400
