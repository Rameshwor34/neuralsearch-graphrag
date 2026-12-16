"""The load-test script against a tiny stand-in server."""

from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "load_test.py"
spec = importlib.util.spec_from_file_location("load_test", SCRIPT)
assert spec and spec.loader
load_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(load_test)


class Handler(BaseHTTPRequestHandler):
    seen: ClassVar[list[dict]] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.seen.append({"body": body, "key": self.headers.get("X-API-Key")})
        status = 400 if body["mode"] == "broken" else 200
        payload = json.dumps({"results": [], "cached": body["query"] == "cached"}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture()
def server():
    Handler.seen = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_percentile_is_nearest_rank():
    values = [float(v) for v in range(1, 101)]
    assert load_test.percentile(values, 50) == 50.0
    assert load_test.percentile(values, 95) == 95.0
    assert load_test.percentile([], 95) == 0.0


def test_passing_run_reports_latency_and_unique_queries(server, capsys):
    code = load_test.main(
        [
            "--url",
            server,
            "--requests",
            "12",
            "--concurrency",
            "4",
            "--api-key",
            "k1",
            "--mode",
            "bm25",
            "--max-p95-ms",
            "5000",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report["passed"] and report["statuses"] == {"200": 12}
    assert report["latency_ms"]["p95"] >= report["latency_ms"]["p50"] > 0
    queries = {item["body"]["query"] for item in Handler.seen}
    assert len(queries) == 12 and {item["key"] for item in Handler.seen} == {"k1"}


def test_failures_and_slow_runs_fail_the_gate(server, capsys):
    assert load_test.main(["--url", server, "--requests", "3", "--mode", "broken"]) == 1
    assert json.loads(capsys.readouterr().out)["failed"] == 3
    assert load_test.main(["--url", server, "--requests", "3", "--max-p95-ms", "0"]) == 1


def test_cache_share_and_unreachable_server(server, capsys):
    load_test.main(["--url", server, "--requests", "4", "--no-unique", "--query", "cached"])
    assert json.loads(capsys.readouterr().out)["cached_share"] == 1.0
    assert load_test.main(["--url", "http://127.0.0.1:9", "--requests", "2", "--timeout", "1"]) == 1
    assert json.loads(capsys.readouterr().out)["statuses"] == {"0": 2}
