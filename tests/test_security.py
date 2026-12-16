"""API keys, rate limits, CORS, concurrency and timeouts (stub service, no models)."""

from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from neuralsearch.api.main import create_app
from neuralsearch.api.security import RateLimiter, SecuritySettings, key_id
from neuralsearch.api.service import SearchService

CORPUS = {"d1": "aspirin reduces heart attacks", "d2": "statins lower cholesterol"}


class StubRetriever:
    def __init__(self, ranking, delay: float = 0.0):
        self.ranking = ranking
        self.delay = delay
        self.running = 0
        self.peak = 0
        self._lock = threading.Lock()

    def search(self, query: str, k: int = 100):
        with self._lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
        try:
            time.sleep(self.delay)
            return self.ranking[:k]
        finally:
            with self._lock:
                self.running -= 1

    def stats(self):
        return {"backend": "stub"}


def make_client(delay: float = 0.0, **settings) -> tuple[TestClient, StubRetriever]:
    slow = StubRetriever([("d1", 1.0), ("d2", 0.5)], delay=delay)
    service = SearchService(
        corpus_ids=list(CORPUS),
        texts=CORPUS,
        retrievers={"bm25": slow, "hybrid": StubRetriever([("d2", 1.0)])},
    )
    app = create_app(service=service, bootstrap=False, security=SecuritySettings(**settings))
    return TestClient(app), slow


SEARCH = {"query": "aspirin", "mode": "bm25", "k": 1}


# ------------------------------------------------------------------ API keys
def test_without_keys_everything_is_open():
    client, _ = make_client()
    assert client.post("/search", json=SEARCH).status_code == 200
    assert client.get("/metrics").status_code == 200
    assert client.get("/health").json()["auth"] == "none"


def test_keys_protect_every_route_but_health_and_the_page():
    client, _ = make_client(api_keys=frozenset({"secret-1", "secret-2"}))
    for method, path, kwargs in [
        ("post", "/search", {"json": SEARCH}),
        ("post", "/compare", {"json": {"query": "aspirin"}}),
        ("post", "/answer", {"json": {"query": "aspirin"}}),
        ("get", "/explain", {"params": {"query": "aspirin"}}),
        ("get", "/communities", {}),
        ("get", "/modes", {}),
        ("get", "/metrics", {}),
    ]:
        response = getattr(client, method)(path, **kwargs)
        assert response.status_code == 401, path
        assert response.headers["www-authenticate"] == "Bearer"
    assert client.get("/health").status_code == 200
    assert client.get("/health").json()["auth"] == "api-key"
    assert client.get("/").status_code == 200


def test_key_accepted_as_header_or_bearer_token_and_wrong_key_rejected():
    client, _ = make_client(api_keys=frozenset({"secret-1"}))
    assert client.post("/search", json=SEARCH, headers={"X-API-Key": "secret-1"}).status_code == 200
    bearer = {"Authorization": "Bearer secret-1"}
    assert client.post("/search", json=SEARCH, headers=bearer).status_code == 200
    assert client.post("/search", json=SEARCH, headers={"X-API-Key": "secret-2"}).status_code == 401
    assert (
        client.post("/search", json=SEARCH, headers={"Authorization": "Basic x"}).status_code == 401
    )


def test_metrics_can_be_left_public_for_a_scraper():
    client, _ = make_client(api_keys=frozenset({"k"}), metrics_public=True)
    assert client.get("/metrics").status_code == 200
    assert client.post("/search", json=SEARCH).status_code == 401


def test_keys_from_env_and_file(tmp_path, monkeypatch):
    keys = tmp_path / "keys.txt"
    keys.write_text("# team keys\nfile-key   # ops\n\n")
    monkeypatch.setenv("NEURALSEARCH_API_KEYS", " env-key , ")
    monkeypatch.setenv("NEURALSEARCH_API_KEYS_FILE", str(keys))
    monkeypatch.setenv("NEURALSEARCH_RATE_LIMIT", "120/minute")
    monkeypatch.setenv("NEURALSEARCH_CORS_ORIGINS", "https://shop.example, ")
    settings = SecuritySettings.from_env()
    assert settings.api_keys == {"env-key", "file-key"}
    assert settings.rate == (120, 60.0)
    assert settings.cors_origins == ("https://shop.example",)
    assert key_id("env-key").startswith("key-") and "env-key" not in key_id("env-key")


@pytest.mark.parametrize("value", ["sixty/minute", "60/fortnight", "0/second", "60"])
def test_bad_rate_limit_setting_is_rejected(monkeypatch, value):
    monkeypatch.setenv("NEURALSEARCH_RATE_LIMIT", value)
    with pytest.raises(ValueError, match="NEURALSEARCH_RATE_LIMIT"):
        SecuritySettings.from_env()


# --------------------------------------------------------------- rate limits
def test_rate_limiter_refills_over_time():
    now = [0.0]
    limiter = RateLimiter(count=2, period=10.0, clock=lambda: now[0])
    assert limiter.check("a") == 0 and limiter.check("a") == 0
    assert limiter.check("a") == pytest.approx(5.0)
    assert limiter.check("b") == 0  # callers have separate buckets
    now[0] = 5.0
    assert limiter.check("a") == 0


def test_rate_limit_returns_429_with_retry_after_per_key():
    client, _ = make_client(api_keys=frozenset({"a", "b"}), rate=(2, 60.0))
    for _ in range(2):
        assert client.post("/search", json=SEARCH, headers={"X-API-Key": "a"}).status_code == 200
    blocked = client.post("/search", json=SEARCH, headers={"X-API-Key": "a"})
    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) >= 1
    assert client.post("/search", json=SEARCH, headers={"X-API-Key": "b"}).status_code == 200


# ---------------------------------------------------------------------- CORS
def test_cors_only_for_configured_origins():
    client, _ = make_client(cors_origins=("https://shop.example",))
    preflight = {
        "Origin": "https://shop.example",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "x-api-key, content-type",
    }
    allowed = client.options("/search", headers=preflight)
    assert allowed.headers["access-control-allow-origin"] == "https://shop.example"
    other = client.options("/search", headers={**preflight, "Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers

    plain, _ = make_client()
    response = plain.post("/search", json=SEARCH, headers={"Origin": "https://shop.example"})
    assert "access-control-allow-origin" not in response.headers


# ------------------------------------------------- concurrency and timeouts
def test_slow_request_times_out_with_504():
    client, _ = make_client(delay=0.5, request_timeout_s=0.1)
    response = client.post("/search", json=SEARCH)
    assert response.status_code == 504


def test_concurrency_limit_bounds_parallel_work():
    client, slow = make_client(delay=0.2, max_concurrency=2, request_timeout_s=5.0)
    results: list[int] = []

    def call() -> None:
        results.append(client.post("/search", json=SEARCH).status_code)

    # One event loop for every request, as under uvicorn.
    with client:
        threads = [threading.Thread(target=call) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert results == [200] * 6
    assert slow.peak <= 2


def test_busy_server_answers_503_when_no_slot_frees_in_time():
    client, _ = make_client(delay=0.6, max_concurrency=1, request_timeout_s=0.2)
    codes: list[int] = []

    def call() -> None:
        codes.append(client.post("/search", json=SEARCH).status_code)

    with client:
        first = threading.Thread(target=call)
        first.start()
        time.sleep(0.05)
        second = client.post("/search", json=SEARCH)
        first.join()
    assert codes == [504]
    assert second.status_code == 503
    assert second.headers["retry-after"] == "5"


# ------------------------------------------------------------ input checks
def test_compare_rejects_unknown_modes_instead_of_skipping_them():
    client, _ = make_client()
    response = client.post("/compare", json={"query": "aspirin", "modes": ["bm25", "nope"]})
    assert response.status_code == 400
    assert "nope" in response.json()["detail"]


def test_explain_rejects_oversized_input():
    client, _ = make_client()
    assert client.get("/explain", params={"query": "x" * 1001}).status_code == 422
    assert client.get("/explain", params={"query": "x", "k": 51}).status_code == 422
