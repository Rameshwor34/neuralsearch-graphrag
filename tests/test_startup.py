"""Background start-up, liveness and readiness (stub builders, no models)."""

from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from neuralsearch.api.main import create_app
from neuralsearch.api.service import SearchService
from neuralsearch.data.corpus import CorpusError

SEARCH = {"query": "aspirin", "mode": "bm25", "k": 1}


class StubRetriever:
    def search(self, query: str, k: int = 100):
        return [("d1", 1.0)][:k]

    def stats(self):
        return {"backend": "stub"}


def stub_service() -> SearchService:
    return SearchService(
        corpus_ids=["d1"], texts={"d1": "aspirin"}, retrievers={"bm25": StubRetriever()}
    )


def wait_until_ready(client: TestClient, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if client.get("/health/ready").status_code == 200:
            return
        time.sleep(0.02)
    raise AssertionError("service never became ready")


def test_requests_get_503_while_the_index_builds_then_succeed():
    release = threading.Event()

    def slow_builder() -> SearchService:
        release.wait(5)
        return stub_service()

    with TestClient(create_app(builder=slow_builder)) as client:
        assert client.get("/health/live").json() == {"status": "alive"}
        ready = client.get("/health/ready")
        assert ready.status_code == 503
        assert ready.json()["status"] == "starting"
        assert client.get("/health").json()["status"] == "starting"

        busy = client.post("/search", json=SEARCH)
        assert busy.status_code == 503
        assert busy.headers["retry-after"] == "10"
        assert "starting" in busy.json()["detail"]

        release.set()
        wait_until_ready(client)
        assert client.post("/search", json=SEARCH).status_code == 200
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["documents"] == 1


def test_build_starts_at_startup_not_on_the_first_request():
    calls: list[float] = []

    def builder() -> SearchService:
        calls.append(time.monotonic())
        return stub_service()

    with TestClient(create_app(builder=builder)) as client:
        wait_until_ready(client)
    assert len(calls) == 1


def test_lazy_start_waits_for_the_first_request(monkeypatch):
    monkeypatch.setenv("NEURALSEARCH_LAZY_START", "1")
    calls: list[int] = []

    def builder() -> SearchService:
        calls.append(1)
        return stub_service()

    with TestClient(create_app(builder=builder)) as client:
        assert client.get("/health").json()["status"] == "idle"
        assert calls == []
        assert client.post("/search", json=SEARCH).status_code == 503
        wait_until_ready(client)
        assert client.post("/search", json=SEARCH).status_code == 200
    assert calls == [1]


def test_failed_build_is_reported_not_retried_silently():
    def broken() -> SearchService:
        raise CorpusError("docs.jsonl: row 3 has no text field")

    with TestClient(create_app(builder=broken)) as client:
        deadline = time.monotonic() + 5
        while client.get("/health").json()["status"] == "starting":
            assert time.monotonic() < deadline
            time.sleep(0.02)
        ready = client.get("/health/ready")
        assert ready.status_code == 503
        assert ready.json() == {
            "status": "failed",
            "error": "corpus error: docs.jsonl: row 3 has no text field",
        }
        failed = client.post("/search", json=SEARCH)
        assert failed.status_code == 503
        assert "row 3 has no text field" in failed.json()["detail"]
        assert client.get("/health/live").status_code == 200


def test_unexpected_errors_are_reported_with_their_type():
    def broken() -> SearchService:
        raise RuntimeError("encoder download failed")

    with TestClient(create_app(builder=broken)) as client:
        deadline = time.monotonic() + 5
        while client.get("/health").json()["status"] == "starting":
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert "RuntimeError('encoder download failed')" in client.get("/health").json()["error"]


def test_no_service_and_no_bootstrap_is_unavailable():
    client = TestClient(create_app(bootstrap=False))
    assert client.get("/health/ready").json()["status"] == "unavailable"
    assert client.post("/search", json=SEARCH).status_code == 503


def test_injected_service_is_ready_at_once():
    client = TestClient(create_app(service=stub_service(), bootstrap=False))
    assert client.get("/health/ready").status_code == 200
    assert client.post("/search", json=SEARCH).status_code == 200
