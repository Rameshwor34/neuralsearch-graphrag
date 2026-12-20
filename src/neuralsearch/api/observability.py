"""Logs, request ids and metrics for the HTTP API.

* ``configure_logging`` sets up the ``neuralsearch`` loggers: one JSON object
  per line when ``NEURALSEARCH_LOG_FORMAT=json`` (the Docker image's default),
  readable text otherwise. ``NEURALSEARCH_LOG_LEVEL`` sets the level (INFO).
* ``RequestContext`` is ASGI middleware: it gives every request an id (the
  caller's ``X-Request-ID`` when it is safe to echo, a new one otherwise),
  returns it in the response, puts it on every log line written while the
  request runs, logs one access line, and records HTTP metrics.
* ``Histogram`` and ``HttpMetrics`` render Prometheus text exposition.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable, MutableMapping, Sequence
from contextvars import ContextVar
from typing import Any

request_id_var: ContextVar[str] = ContextVar("neuralsearch_request_id", default="-")
trace_id_var: ContextVar[str] = ContextVar("neuralsearch_trace_id", default="-")

_SAFE_ID = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
_HANDLER_NAME = "neuralsearch-handler"

#: W3C trace-context: ``00-<32 hex trace id>-<16 hex span id>-<2 hex flags>``.
_TRACEPARENT = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")

#: Latency buckets in seconds, from a cached BM25 lookup to a cold rerank.
LATENCY_BUCKETS_S: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
)


class JsonFormatter(logging.Formatter):
    """One JSON object per line, with the request id and any ``fields`` extra."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", request_id_var.get()),
            "trace_id": getattr(record, "trace_id", trace_id_var.get()),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["error"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class TextFormatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__(
            "%(asctime)s %(levelname)s %(name)s [%(request_id)s][%(trace_id)s] %(message)s"
        )

    def format(self, record: logging.LogRecord) -> str:
        if not hasattr(record, "request_id"):
            record.request_id = request_id_var.get()
        if not hasattr(record, "trace_id"):
            record.trace_id = trace_id_var.get()
        text = super().format(record)
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict) and fields:
            text += " " + " ".join(f"{key}={value}" for key, value in fields.items())
        return text


def configure_logging(fmt: str | None = None, level: str | None = None) -> logging.Logger:
    """Attach one handler to the ``neuralsearch`` logger (idempotent)."""
    from neuralsearch import settings as cfg

    fmt = (fmt or cfg.value("NEURALSEARCH_LOG_FORMAT")).strip().lower()
    level = (level or cfg.value("NEURALSEARCH_LOG_LEVEL")).strip().upper()
    if fmt not in {"json", "text"}:
        raise ValueError(f"NEURALSEARCH_LOG_FORMAT must be json or text, got {fmt!r}")
    root = logging.getLogger("neuralsearch")
    for handler in list(root.handlers):
        if handler.get_name() == _HANDLER_NAME:
            root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    root.addHandler(handler)
    root.setLevel(level)
    root.propagate = False
    return root


class Histogram:
    """Cumulative histogram per label value, rendered in Prometheus format."""

    def __init__(self, buckets: Sequence[float] = LATENCY_BUCKETS_S) -> None:
        self.buckets = tuple(sorted(buckets))
        self._counts: dict[str, list[int]] = {}
        self._sums: dict[str, float] = {}
        self._lock = threading.Lock()

    def observe(self, label: str, value: float) -> None:
        with self._lock:
            counts = self._counts.setdefault(label, [0] * (len(self.buckets) + 1))
            for i, bound in enumerate(self.buckets):
                if value <= bound:
                    counts[i] += 1
            counts[-1] += 1
            self._sums[label] = self._sums.get(label, 0.0) + value

    def count(self, label: str) -> int:
        with self._lock:
            return self._counts.get(label, [0])[-1]

    def render(self, name: str, help_text: str, label_name: str) -> list[str]:
        lines = [f"# HELP {name} {help_text}", f"# TYPE {name} histogram"]
        with self._lock:
            for label in sorted(self._counts):
                counts = self._counts[label]
                tag = f'{label_name}="{_escape(label)}"'
                for bound, count in zip(self.buckets, counts, strict=False):
                    lines.append(f'{name}_bucket{{{tag},le="{bound:g}"}} {count}')
                lines.append(f'{name}_bucket{{{tag},le="+Inf"}} {counts[-1]}')
                lines.append(f"{name}_sum{{{tag}}} {self._sums[label]:.6f}")
                lines.append(f"{name}_count{{{tag}}} {counts[-1]}")
        return lines


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def traceparent(trace_id: str, span_id: str, sampled: bool = True) -> str:
    """Build a W3C trace-context ``traceparent`` header value."""
    flags = "01" if sampled else "00"
    return f"00-{trace_id}-{span_id}-{flags}"


def parse_traceparent(header: str | None) -> tuple[str, str, bool] | None:
    """Parse an incoming ``traceparent`` into ``(trace_id, span_id, sampled)``."""
    if not header:
        return None
    match = _TRACEPARENT.match(header.strip())
    if not match:
        return None
    return match.group(1), match.group(2), match.group(3) == "01"


def route_label(path: str) -> str:
    """A bounded label for a request path (ids never become label values)."""
    if path in KNOWN_ROUTES:
        return path
    if path.startswith("/documents/"):
        return "/documents/{id}"
    if path.startswith("/conversation/"):
        rest = path[len("/conversation/") :]
        if rest.endswith("/history") and rest != "/history":
            return "/conversation/{id}/history"
        if rest and "/" not in rest:
            return "/conversation/{id}"
    return "other"


KNOWN_ROUTES = frozenset(
    {
        "/",
        "/search",
        "/search/batch",
        "/compare",
        "/answer",
        "/answer/stream",
        "/conversation/answer",
        "/explain",
        "/communities",
        "/modes",
        "/collections",
        "/documents",
        "/health",
        "/health/live",
        "/health/ready",
        "/metrics",
    }
)


class HttpMetrics:
    """Requests by route and status, and latency by route."""

    def __init__(self) -> None:
        self.latency = Histogram()
        self._requests: Counter[tuple[str, str, int]] = Counter()
        self._lock = threading.Lock()

    def record(self, method: str, route: str, status: int, seconds: float) -> None:
        with self._lock:
            self._requests[(method, route, status)] += 1
        self.latency.observe(route, seconds)

    def requests(self) -> dict[tuple[str, str, int], int]:
        with self._lock:
            return dict(self._requests)

    def render(self) -> list[str]:
        lines = [
            "# HELP neuralsearch_http_requests_total HTTP requests by route and status.",
            "# TYPE neuralsearch_http_requests_total counter",
        ]
        for (method, route, status), count in sorted(self.requests().items()):
            lines.append(
                f'neuralsearch_http_requests_total{{method="{method}",route="{route}",'
                f'status="{status}"}} {count}'
            )
        lines += self.latency.render(
            "neuralsearch_http_request_duration_seconds",
            "HTTP request latency by route.",
            "route",
        )
        return lines


Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

access_log = logging.getLogger("neuralsearch.access")
error_log = logging.getLogger("neuralsearch.errors")

#: Probes and scrapes are logged at DEBUG so they do not drown real traffic.
QUIET_ROUTES = frozenset({"/health", "/health/live", "/health/ready", "/metrics"})


class RequestContext:
    """ASGI middleware: request id, access log line and HTTP metrics."""

    def __init__(self, app: ASGIApp, metrics: HttpMetrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming_id = ""
        incoming_trace = ""
        for key, value in scope.get("headers") or []:
            if key == b"x-request-id":
                incoming_id = value.decode("latin-1").strip()
            elif key == b"traceparent":
                incoming_trace = value.decode("latin-1").strip()
        request_id = incoming_id if _SAFE_ID.match(incoming_id) else uuid.uuid4().hex
        token = request_id_var.set(request_id)

        tracing = False
        try:
            from neuralsearch import settings as cfg

            tracing = bool(cfg.value("NEURALSEARCH_TRACING"))
        except Exception:
            tracing = False

        if tracing:
            parsed = parse_traceparent(incoming_trace or None)
            if parsed:
                trace_id, span_id, _sampled = parsed
            else:
                trace_id = uuid.uuid4().hex
                span_id = uuid.uuid4().hex
            trace_token = trace_id_var.set(trace_id)
        else:
            trace_token = None

        started = time.perf_counter()
        status = 500
        response_started = False

        async def send_with_id(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                if response_started:
                    # The response already started (for example the app raised
                    # while sending the body); a second start is not allowed.
                    return
                response_started = True
                status = int(message["status"])
                headers = list(message.get("headers") or [])
                headers.append((b"x-request-id", request_id.encode("latin-1")))
                if tracing and trace_id:
                    headers.append(
                        (b"traceparent", traceparent(trace_id, span_id).encode("latin-1"))
                    )
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            # An unhandled error: answer 500 ourselves so the caller still gets
            # the request id to quote, and log the trace once, with that id.
            error_log.exception(
                "unhandled error", extra={"fields": {"path": scope.get("path", "")}}
            )
            if response_started:
                raise
            body = json.dumps(
                {"detail": "internal server error", "request_id": request_id}
            ).encode()
            await send_with_id(
                {
                    "type": "http.response.start",
                    "status": 500,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode()),
                    ],
                }
            )
            await send_with_id({"type": "http.response.body", "body": body})
        finally:
            seconds = time.perf_counter() - started
            route = route_label(scope.get("path", ""))
            method = scope.get("method", "GET")
            self.metrics.record(method, route, status, seconds)
            state = scope.get("state") or {}
            caller = state.get("caller", "-") if isinstance(state, dict) else "-"
            access_log.log(
                logging.DEBUG if route in QUIET_ROUTES and status < 400 else logging.INFO,
                "%s %s %d",
                method,
                route,
                status,
                extra={
                    "fields": {
                        "method": method,
                        "route": route,
                        "status": status,
                        "duration_ms": round(seconds * 1000.0, 2),
                        "caller": caller,
                        "trace_id": trace_id_var.get(),
                    }
                },
            )
            request_id_var.reset(token)
            if trace_token is not None:
                trace_id_var.reset(trace_token)
