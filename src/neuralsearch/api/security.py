"""Access control and load protection for the HTTP API.

Everything here is configured by environment variable and is off by default, so
local development and the tests behave as before. A deployment turns on what it
needs:

``NEURALSEARCH_API_KEYS``
    Comma-separated keys. When set, every route except ``/``, the ``/health``
    probes and the static UI needs ``X-API-Key: <key>`` or ``Authorization: Bearer <key>``.
``NEURALSEARCH_API_KEYS_FILE``
    A file with one key per line (``#`` comments allowed), for secrets mounted
    by Docker or Kubernetes. Combined with ``NEURALSEARCH_API_KEYS``.
``NEURALSEARCH_ADMIN_KEYS`` / ``NEURALSEARCH_ADMIN_KEYS_FILE``
    Keys that may also add and delete documents. When set, only these keys
    may change documents; when unset, any API key may. With no keys at all,
    document changes are refused unless ``NEURALSEARCH_OPEN_WRITES=1``.
``NEURALSEARCH_WRITE_TIMEOUT_S``
    Seconds a document change may take before it answers 504 (default 300);
    encoding a large batch takes longer than a search.
``NEURALSEARCH_METRICS_PUBLIC``
    ``1`` leaves ``/metrics`` open for a scraper on a private network.
``NEURALSEARCH_RATE_LIMIT``
    ``<count>/<second|minute|hour>``, for example ``60/minute``, per API key, or
    per client address when no keys are configured. Over the limit the API
    answers 429 with ``Retry-After``.
``NEURALSEARCH_CORS_ORIGINS``
    Comma-separated origins allowed to call the API from a browser. Unset
    means same-origin only.
``NEURALSEARCH_MAX_CONCURRENCY``
    How many search, answer or explain calls may run at once (default 4).
    Later calls wait for a free slot until the request timeout.
``NEURALSEARCH_REQUEST_TIMEOUT_S``
    Seconds before a request answers 504 (default 30). The work itself cannot
    be interrupted, so its slot stays taken until it finishes; that keeps a
    burst of slow queries from piling unbounded work onto the CPU.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from fastapi import HTTPException, Request
from starlette.concurrency import run_in_threadpool

T = TypeVar("T")

_PERIODS = {"second": 1.0, "minute": 60.0, "hour": 3600.0}


def _parse_rate(value: str) -> tuple[int, float] | None:
    value = value.strip().lower()
    if not value:
        return None
    try:
        count_text, period_text = value.split("/", 1)
        count = int(count_text)
        period = _PERIODS[period_text.strip().rstrip("s")]
    except (ValueError, KeyError) as exc:
        raise ValueError(
            f"NEURALSEARCH_RATE_LIMIT must look like 60/minute, got {value!r}"
        ) from exc
    if count <= 0:
        raise ValueError("NEURALSEARCH_RATE_LIMIT needs a positive count")
    return count, period


def _read_keys(inline: str, file: str) -> frozenset[str]:
    keys = {part.strip() for part in inline.split(",") if part.strip()}
    if file:
        for line in Path(file).read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                keys.add(line)
    return frozenset(keys)


@dataclass(frozen=True)
class SecuritySettings:
    api_keys: frozenset[str] = frozenset()
    admin_keys: frozenset[str] = frozenset()
    open_writes: bool = False
    write_timeout_s: float = 300.0
    metrics_public: bool = False
    rate: tuple[int, float] | None = None
    cors_origins: tuple[str, ...] = ()
    max_concurrency: int = 4
    request_timeout_s: float = 30.0

    @classmethod
    def from_env(cls) -> SecuritySettings:
        env = os.environ
        concurrency = int(env.get("NEURALSEARCH_MAX_CONCURRENCY", "4"))
        timeout = float(env.get("NEURALSEARCH_REQUEST_TIMEOUT_S", "30"))
        if concurrency < 1:
            raise ValueError("NEURALSEARCH_MAX_CONCURRENCY must be at least 1")
        if timeout <= 0:
            raise ValueError("NEURALSEARCH_REQUEST_TIMEOUT_S must be positive")
        return cls(
            api_keys=_read_keys(
                env.get("NEURALSEARCH_API_KEYS", ""), env.get("NEURALSEARCH_API_KEYS_FILE", "")
            ),
            admin_keys=_read_keys(
                env.get("NEURALSEARCH_ADMIN_KEYS", ""),
                env.get("NEURALSEARCH_ADMIN_KEYS_FILE", ""),
            ),
            open_writes=env.get("NEURALSEARCH_OPEN_WRITES", "").strip() in {"1", "true"},
            write_timeout_s=float(env.get("NEURALSEARCH_WRITE_TIMEOUT_S", "300")),
            metrics_public=env.get("NEURALSEARCH_METRICS_PUBLIC", "").strip() in {"1", "true"},
            rate=_parse_rate(env.get("NEURALSEARCH_RATE_LIMIT", "")),
            cors_origins=tuple(
                origin.strip()
                for origin in env.get("NEURALSEARCH_CORS_ORIGINS", "").split(",")
                if origin.strip()
            ),
            max_concurrency=concurrency,
            request_timeout_s=timeout,
        )

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_keys or self.admin_keys)

    @property
    def all_keys(self) -> frozenset[str]:
        return self.api_keys | self.admin_keys


@dataclass
class RateLimiter:
    """Token bucket per caller; ``count`` requests per ``period`` seconds."""

    count: int
    period: float
    clock: Callable[[], float] = time.monotonic
    _buckets: dict[str, tuple[float, float]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def check(self, caller: str) -> float:
        """Take one token for ``caller``; return 0, or the seconds to wait."""
        refill = self.count / self.period
        now = self.clock()
        with self._lock:
            tokens, last = self._buckets.get(caller, (float(self.count), now))
            tokens = min(float(self.count), tokens + (now - last) * refill)
            if tokens >= 1.0:
                self._buckets[caller] = (tokens - 1.0, now)
                return 0.0
            self._buckets[caller] = (tokens, now)
            if len(self._buckets) > 10_000:  # forget idle callers
                self._buckets = {
                    key: value
                    for key, value in self._buckets.items()
                    if now - value[1] < self.period
                }
            return (1.0 - tokens) / refill


def _presented_key(request: Request) -> str | None:
    key = request.headers.get("x-api-key")
    if key:
        return key.strip()
    auth = request.headers.get("authorization", "")
    scheme, _, token = auth.partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        return token.strip()
    return None


def key_id(key: str) -> str:
    """Short, non-reversible label for a key (safe for logs and metrics)."""
    return "key-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


class Guard:
    """Authentication, rate limiting and bounded execution for API routes."""

    def __init__(self, settings: SecuritySettings | None = None) -> None:
        self.settings = settings or SecuritySettings.from_env()
        rate = self.settings.rate
        self.limiter = RateLimiter(*rate) if rate else None
        self._slots: asyncio.Semaphore | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    # ------------------------------------------------------------- identity
    def authenticate(self, request: Request) -> str:
        """Return the caller's identity, or raise 401."""
        if not self.settings.auth_enabled:
            client = request.client.host if request.client else "unknown"
            return f"ip-{client}"
        presented = _presented_key(request)
        if presented is not None and _matches(presented, self.settings.all_keys):
            return key_id(presented)
        raise HTTPException(
            status_code=401,
            detail="missing or invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    def limit(self, caller: str) -> None:
        if self.limiter is None:
            return
        wait = self.limiter.check(caller)
        if wait > 0:
            raise HTTPException(
                status_code=429,
                detail="rate limit exceeded",
                headers={"Retry-After": str(max(1, math.ceil(wait)))},
            )

    async def __call__(self, request: Request) -> str:
        """FastAPI dependency: authenticate, then rate-limit."""
        caller = self.authenticate(request)
        self.limit(caller)
        request.state.caller = caller
        return caller

    async def write_access(self, request: Request) -> str:
        """FastAPI dependency for routes that change documents."""
        settings = self.settings
        if not settings.auth_enabled and not settings.open_writes:
            raise HTTPException(
                status_code=403,
                detail=(
                    "document changes need an API key: set NEURALSEARCH_ADMIN_KEYS "
                    "(or NEURALSEARCH_API_KEYS), or NEURALSEARCH_OPEN_WRITES=1 for local use"
                ),
            )
        caller = self.authenticate(request)
        if settings.admin_keys:
            presented = _presented_key(request) or ""
            if not _matches(presented, settings.admin_keys):
                raise HTTPException(status_code=403, detail="this key may not change documents")
        self.limit(caller)
        request.state.caller = caller
        return caller

    async def metrics_access(self, request: Request) -> None:
        if not self.settings.metrics_public:
            self.authenticate(request)

    # ------------------------------------------------------------ execution
    def _semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._slots is None or self._loop is not loop:
            self._slots = asyncio.Semaphore(self.settings.max_concurrency)
            self._loop = loop
        return self._slots

    async def run(
        self, func: Callable[..., T], *args: Any, timeout_s: float | None = None, **kwargs: Any
    ) -> T:
        """Run blocking ``func`` in the thread pool within the concurrency and time limits."""
        timeout = timeout_s or self.settings.request_timeout_s
        deadline = time.monotonic() + timeout
        slots = self._semaphore()
        try:
            await asyncio.wait_for(slots.acquire(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=503,
                detail="server busy; try again shortly",
                headers={"Retry-After": "5"},
            ) from exc
        task = asyncio.ensure_future(run_in_threadpool(func, *args, **kwargs))
        # The slot is released when the work ends, not when the caller gives up.
        task.add_done_callback(lambda _: slots.release())
        remaining = max(0.001, deadline - time.monotonic())
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
        except asyncio.TimeoutError as exc:
            task.add_done_callback(_consume_exception)
            raise HTTPException(status_code=504, detail="request timed out") from exc


def _matches(presented: str, keys: frozenset[str]) -> bool:
    """Constant-time comparison against every key (no early exit on a match)."""
    found = False
    for key in keys:
        found |= hmac.compare_digest(presented.encode("utf-8"), key.encode("utf-8"))
    return found


def _consume_exception(task: asyncio.Future[Any]) -> None:
    if not task.cancelled():
        task.exception()
