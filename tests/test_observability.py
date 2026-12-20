"""Request ids, JSON logs, Prometheus metrics and loud mode failures."""

from __future__ import annotations

import io
import json
import logging
import re
import threading

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from neuralsearch.api import bootstrap
from neuralsearch.api.main import create_app
from neuralsearch.api.observability import (
    Histogram,
    JsonFormatter,
    configure_logging,
    request_id_var,
    route_label,
)
from neuralsearch.api.service import SearchService

CORPUS = {"d1": "aspirin reduces heart attack risk", "d2": "statins lower cholesterol"}


class Stub:
    def __init__(self, name, ranking, fail=False):
        self.name = name
        self.ranking = ranking
        self.fail = fail

    def search(self, query, k=100):
        if self.fail:
            raise RuntimeError("index exploded")
        return self.ranking[:k]


def make_service(**kwargs):
    retrievers = {
        "bm25": Stub("bm25", [("d1", 2.0), ("d2", 1.0)]),
        "dense": Stub("dense", [("d2", 0.9)], fail=kwargs.pop("dense_fails", False)),
    }
    return SearchService(corpus_ids=list(CORPUS), texts=CORPUS, retrievers=retrievers, **kwargs)


@pytest.fixture
def client():
    return TestClient(create_app(service=make_service(), bootstrap=False))


@pytest.fixture
def captured():
    """Collect neuralsearch log records as JSON lines."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("neuralsearch")
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    try:
        yield lambda: [json.loads(line) for line in stream.getvalue().splitlines() if line]
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)


# ---------------------------------------------------------------- request ids
def test_every_response_carries_a_request_id(client):
    first = client.get("/health").headers["x-request-id"]
    second = client.get("/health").headers["x-request-id"]
    assert re.fullmatch(r"[0-9a-f]{32}", first)
    assert first != second


def test_a_safe_caller_request_id_is_echoed(client):
    response = client.get("/health", headers={"X-Request-ID": "trace-42.a:b"})
    assert response.headers["x-request-id"] == "trace-42.a:b"


@pytest.mark.parametrize("bad", ["has space", "x" * 65, "new\\nline", "<script>"])
def test_an_unsafe_caller_request_id_is_replaced(client, bad):
    response = client.get("/health", headers={"X-Request-ID": bad})
    assert response.headers["x-request-id"] != bad
    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["x-request-id"])


def test_errors_also_carry_a_request_id(client):
    response = client.post("/search", json={"query": "x", "mode": "graph"})
    assert response.status_code == 400
    assert "x-request-id" in response.headers


# ------------------------------------------------------------------- logging
def test_access_log_line_is_json_with_the_request_id(client, captured):
    client.post(
        "/search", json={"query": "aspirin", "mode": "bm25"}, headers={"X-Request-ID": "abc"}
    )
    lines = [r for r in captured() if r["logger"] == "neuralsearch.access"]
    assert lines, "no access log line"
    line = lines[-1]
    assert line["request_id"] == "abc"
    assert line["route"] == "/search" and line["status"] == 200 and line["method"] == "POST"
    assert line["duration_ms"] >= 0
    assert line["caller"].startswith("ip-")
    assert "aspirin" not in json.dumps(line), "queries must not be logged"


def test_probes_are_logged_quietly(client, captured):
    client.get("/health/live")
    probe = [r for r in captured() if r.get("route") == "/health/live"]
    assert probe and probe[-1]["level"] == "debug"


def test_search_failures_are_logged_with_mode_and_trace():
    app = create_app(service=make_service(dense_fails=True), bootstrap=False)
    client = TestClient(app, raise_server_exceptions=False)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("neuralsearch")
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        response = client.post("/search", json={"query": "q", "mode": "dense"})
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
    assert response.status_code == 500
    records = [json.loads(line) for line in stream.getvalue().splitlines()]
    request_id = response.headers["x-request-id"]
    assert response.json() == {"detail": "internal server error", "request_id": request_id}
    failure = next(r for r in records if r["message"] == "search failed")
    assert failure["mode"] == "dense" and failure["error_type"] == "RuntimeError"
    assert failure["request_id"] == request_id
    trace = next(r for r in records if r["logger"] == "neuralsearch.errors")
    assert "index exploded" in trace["error"] and trace["request_id"] == request_id
    access = next(r for r in records if r["logger"] == "neuralsearch.access")
    assert access["status"] == 500 and access["request_id"] == request_id


def test_configure_logging_formats_and_is_idempotent():
    logger = logging.getLogger("neuralsearch")
    before = (list(logger.handlers), logger.level, logger.propagate)
    try:
        configure_logging("json", "warning")
        configure_logging("json", "warning")
        named = [h for h in logger.handlers if h.get_name() == "neuralsearch-handler"]
        assert len(named) == 1 and logger.level == logging.WARNING
        assert isinstance(named[0].formatter, JsonFormatter)
        with pytest.raises(ValueError, match="json or text"):
            configure_logging("xml")
    finally:
        logger.handlers[:] = before[0]
        logger.setLevel(before[1])
        logger.propagate = before[2]


def test_json_formatter_includes_fields_and_context_request_id():
    token = request_id_var.set("rid-1")
    try:
        record = logging.LogRecord(
            "neuralsearch.x", logging.INFO, "", 0, "hello %s", ("you",), None
        )
        record.fields = {"mode": "bm25"}
        payload = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert payload["message"] == "hello you"
    assert payload["request_id"] == "rid-1"
    assert payload["mode"] == "bm25"
    assert payload["level"] == "info"


# ------------------------------------------------------------------- metrics
def test_histogram_buckets_are_cumulative():
    histogram = Histogram(buckets=(0.1, 1.0))
    for value in (0.05, 0.5, 5.0):
        histogram.observe("bm25", value)
    text = "\n".join(histogram.render("lat", "help", "mode"))
    assert 'lat_bucket{mode="bm25",le="0.1"} 1' in text
    assert 'lat_bucket{mode="bm25",le="1"} 2' in text
    assert 'lat_bucket{mode="bm25",le="+Inf"} 3' in text
    assert 'lat_count{mode="bm25"} 3' in text
    assert histogram.count("bm25") == 3


def test_histogram_is_thread_safe():
    histogram = Histogram()
    threads = [
        threading.Thread(target=lambda: [histogram.observe("m", 0.01) for _ in range(500)])
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert histogram.count("m") == 4000


def test_route_labels_are_bounded():
    assert route_label("/search") == "/search"
    assert route_label("/search/batch") == "/search/batch"
    assert route_label("/answer/stream") == "/answer/stream"
    assert route_label("/conversation/answer") == "/conversation/answer"
    assert route_label("/conversation/session-123") == "/conversation/{id}"
    assert route_label("/conversation/session-123/history") == "/conversation/{id}/history"
    assert route_label("/documents/some/secret-id") == "/documents/{id}"
    assert route_label("/wp-admin/../etc") == "other"


def test_metrics_expose_http_search_and_mode_state(client):
    client.post("/search", json={"query": "aspirin", "mode": "bm25"})
    client.post("/search", json={"query": "aspirin", "mode": "bm25"})
    client.get("/nope")
    text = client.get("/metrics").text
    assert 'neuralsearch_http_requests_total{method="POST",route="/search",status="200"} 2' in text
    assert 'neuralsearch_http_requests_total{method="GET",route="other",status="404"} 1' in text
    assert 'neuralsearch_http_request_duration_seconds_count{route="/search"} 2' in text
    assert 'neuralsearch_search_duration_seconds_count{mode="bm25"} 2' in text
    assert 'neuralsearch_mode_up{mode="bm25"} 1' in text
    assert 'neuralsearch_mode_up{mode="graph"} 0' in text
    assert 'neuralsearch_service_state{state="ready"} 1' in text
    assert "neuralsearch_requests_total 2" in text


def test_metrics_count_errors_per_mode():
    client = TestClient(
        create_app(service=make_service(dense_fails=True), bootstrap=False),
        raise_server_exceptions=False,
    )
    client.post("/search", json={"query": "q", "mode": "dense"})
    text = client.get("/metrics").text
    assert 'neuralsearch_errors_by_mode_total{mode="dense"} 1' in text
    assert 'neuralsearch_errors_by_mode_total{mode="bm25"} 0' in text


def test_metrics_answer_while_the_service_is_starting():
    gate = threading.Event()

    def slow_builder():
        gate.wait(5)
        return make_service()

    app = create_app(bootstrap=False, builder=slow_builder)
    with TestClient(app) as client:
        text = client.get("/metrics")
        gate.set()
    assert text.status_code == 200
    assert 'neuralsearch_service_state{state="starting"} 1' in text.text
    assert "neuralsearch_requests_total" not in text.text


def test_disabled_modes_show_in_health_metrics_and_errors():
    service = make_service(disabled_modes={"graph": "ImportError: networkx"})
    client = TestClient(create_app(service=service, bootstrap=False))
    assert client.get("/health").json()["disabled_modes"] == {"graph": "ImportError: networkx"}
    response = client.post("/search", json={"query": "q", "mode": "graph"})
    assert response.status_code == 400
    assert "failed to load" in response.json()["detail"]
    assert 'neuralsearch_mode_up{mode="graph"} 0' in client.get("/metrics").text


# ------------------------------------------------------- loud mode failures
class Runner:
    """Stand-in for BenchmarkRunner; ``fail`` names the parts that raise."""

    fail: frozenset[str] = frozenset()

    def __init__(self, corpus, model, device, **_options):
        self.name = "fake"
        self.doc_ids = list(CORPUS)
        self.text_by_id = dict(CORPUS)

    def _check(self, part):
        if part in self.fail:
            raise ModuleNotFoundError(f"No module named '{part}_lib'")

    def bm25(self):
        self._check("bm25")
        return Stub("bm25", [("d1", 1.0)])

    def dense(self, kind="flat", **kwargs):
        self._check("dense")
        stub = Stub("dense", [("d2", 1.0)])
        stub.index = type("I", (), {"stats": lambda self: {"backend": "flat"}})()
        return stub

    def encoder(self):
        self._check("dense")
        return type("E", (), {"spec": type("S", (), {"hf_name": "x"})})()

    def hybrid(self, parts=None, parallel=False, **options):
        self._check("hybrid")
        return Stub("hybrid", [("d1", 1.0)])

    def rerank(self, base, depth=50):
        self._check("rerank")
        # "rerank-lazy": builds fine, fails on the first search (a model that loads late)
        return Stub("rerank", base.ranking, fail="rerank-lazy" in self.fail)

    def graph(self, base, hops=2):
        self._check("graph")
        stub = Stub("graph", base.ranking)
        stub.graph_obj = None
        stub.seed_k = 5
        stub.expand = lambda seeds, k=100: seeds[:k]
        return stub


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setattr("neuralsearch.bench.pipeline.BenchmarkRunner", Runner)
    monkeypatch.setenv("NEURALSEARCH_DOCUMENT_API", "off")
    monkeypatch.setenv("NEURALSEARCH_DENSE_INDEX", "flat")
    monkeypatch.delenv("NEURALSEARCH_REQUIRED_MODES", raising=False)

    def failing(*parts):
        Runner.fail = frozenset(parts)

    failing()
    return failing


def test_all_modes_load(runner):
    service = bootstrap.build_service(dataset="fake")
    assert service.modes == ["bm25", "dense", "graph", "hybrid", "rerank", "router"]
    assert service.disabled_modes == {}


def test_an_optional_mode_failing_is_switched_off_loudly(runner, captured):
    runner("graph")
    service = bootstrap.build_service(dataset="fake")
    assert "graph" not in service.modes
    assert "ModuleNotFoundError" in service.disabled_modes["graph"]
    errors = [r for r in captured() if r["level"] == "error"]
    assert any("graph mode disabled" in r["message"] for r in errors)


def test_a_mode_that_fails_on_first_search_is_caught_at_start_up(runner):
    runner("rerank-lazy")
    service = bootstrap.build_service(dataset="fake")
    assert "rerank" not in service.modes
    assert "index exploded" in service.disabled_modes["rerank"]


def test_a_required_mode_failing_stops_start_up(runner):
    runner("dense")
    with pytest.raises(bootstrap.StartupError, match="required mode dense"):
        bootstrap.build_service(dataset="fake")


def test_without_dense_the_service_degrades_to_bm25_when_allowed(runner, monkeypatch):
    monkeypatch.setenv("NEURALSEARCH_REQUIRED_MODES", "bm25")
    runner("dense")
    service = bootstrap.build_service(dataset="fake")
    assert service.modes == ["bm25", "graph", "rerank", "router"]
    assert service.disabled_modes["hybrid"] == "needs dense, which did not load"
    assert "dense_lib" in service.disabled_modes["dense"]


def test_required_modes_setting(monkeypatch):
    monkeypatch.setenv("NEURALSEARCH_REQUIRED_MODES", "none")
    assert bootstrap.required_modes() == ()
    monkeypatch.setenv("NEURALSEARCH_REQUIRED_MODES", " bm25 , graph,bm25")
    assert bootstrap.required_modes() == ("bm25", "graph")
    monkeypatch.setenv("NEURALSEARCH_REQUIRED_MODES", "bm25,colbert")
    assert bootstrap.required_modes() == ("bm25", "colbert")
    monkeypatch.setenv("NEURALSEARCH_REQUIRED_MODES", "bm25,nosuchmode")
    with pytest.raises(ValueError, match="nosuchmode"):
        bootstrap.required_modes()


def test_a_failed_build_reports_why_in_readiness(runner):
    runner("bm25")
    app = create_app(bootstrap=False, builder=lambda: bootstrap.build_service(dataset="fake"))
    with TestClient(app) as client:
        for _ in range(200):
            ready = client.get("/health/ready")
            if ready.json()["status"] != "starting":
                break
            threading.Event().wait(0.01)
    assert ready.status_code == 503
    assert "required mode bm25" in ready.json()["error"]
