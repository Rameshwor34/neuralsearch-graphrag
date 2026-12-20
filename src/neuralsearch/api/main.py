"""FastAPI application: /search, /explain, /health, /metrics and the demo UI.

Every search, answer and document route takes an optional ``collection``
(``default`` when left out); see ``neuralsearch.api.collections``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from neuralsearch import __version__
from neuralsearch import settings as cfg
from neuralsearch.api.collections import (
    DEFAULT,
    NAME_PATTERN,
    CollectionRegistry,
    collection_builder,
    discover,
    read_collection_keys,
)
from neuralsearch.api.observability import HttpMetrics, RequestContext, configure_logging
from neuralsearch.api.security import Guard, SecuritySettings, _matches, _presented_key
from neuralsearch.api.service import MAX_WINDOW, MODES, SearchService
from neuralsearch.api.store import MAX_TEXT_CHARS, DocumentError, NewDocument

STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger("neuralsearch.api")


FilterValue = str | int | float | bool | None


def collection_field() -> Any:
    return Field(default=DEFAULT, pattern=NAME_PATTERN, description="collection to use")


def collection_query() -> Any:
    return Query(default=DEFAULT, pattern=NAME_PATTERN, description="collection to use")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    mode: str = Field(default="hybrid")
    k: int = Field(default=10, ge=1, le=100)
    offset: int = Field(default=0, ge=0, le=MAX_WINDOW - 1)
    filters: dict[str, FilterValue | list[FilterValue]] | None = Field(
        default=None,
        max_length=10,
        description="keep results whose fields equal these values (a list means any of them)",
    )
    highlights: bool = True
    collection: str = collection_field()

    @model_validator(mode="after")
    def _window(self) -> SearchRequest:
        if self.offset + self.k > MAX_WINDOW:
            raise ValueError(f"offset + k must be at most {MAX_WINDOW}")
        return self


class BatchSearchItem(BaseModel):
    """One query inside a batch search; shares the batch's collection."""

    query: str = Field(min_length=1, max_length=1000)
    mode: str = Field(default="hybrid")
    k: int = Field(default=10, ge=1, le=100)
    offset: int = Field(default=0, ge=0, le=MAX_WINDOW - 1)
    filters: dict[str, FilterValue | list[FilterValue]] | None = Field(
        default=None,
        max_length=10,
        description="keep results whose fields equal these values (a list means any of them)",
    )
    highlights: bool = True

    @model_validator(mode="after")
    def _window(self) -> BatchSearchItem:
        if self.offset + self.k > MAX_WINDOW:
            raise ValueError(f"offset + k must be at most {MAX_WINDOW}")
        return self


class BatchSearchRequest(BaseModel):
    queries: list[BatchSearchItem] = Field(
        min_length=1,
        max_length=64,
        description="queries to run; served concurrently, capped by MAX_CONCURRENCY",
    )
    collection: str = collection_field()


class CompareRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=50)
    modes: list[str] | None = Field(default=None, max_length=len(MODES))
    collection: str = collection_field()


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    mode: str | None = None
    k: int = Field(default=20, ge=1, le=100)
    collection: str = collection_field()


class StreamAnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    mode: str | None = None
    k: int = Field(default=20, ge=1, le=100)
    collection: str = collection_field()


class ConversationRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=256)
    query: str = Field(min_length=1, max_length=1000)
    mode: str | None = None
    k: int = Field(default=20, ge=1, le=100)
    collection: str = collection_field()


class DocumentIn(BaseModel):
    id: str = Field(min_length=1, max_length=256)
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    title: str = Field(default="", max_length=1000)
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class DocumentsRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=256)
    collection: str = collection_field()


class ServiceHolder:
    """Builds the search service once, in the background, and reports progress.

    States: ``starting`` while the corpus, encoders and indexes load,
    ``ready`` once requests can be served, ``failed`` with the reason when the
    build raised, and ``unavailable`` when there is nothing to build (tests
    that inject no service).
    """

    def __init__(
        self,
        service: SearchService | None,
        builder: Callable[[], SearchService] | None,
    ) -> None:
        self._lock = threading.Lock()
        self.service = service
        self.builder = builder
        self.error = ""
        self.started_at: float | None = None
        self.ready_at: float | None = None
        if service is not None:
            self.status = "ready"
        elif builder is not None:
            self.status = "idle"
        else:
            self.status = "unavailable"

    def queue(self) -> bool:
        """Mark the build as started; False when there is nothing to start."""
        with self._lock:
            if self.status != "idle":
                return False
            self.status = "starting"
            self.started_at = time.time()
            return True

    def start(self) -> None:
        """Start the build in a daemon thread; a no-op after the first call."""
        if self.queue():
            threading.Thread(target=self.build, name="neuralsearch-build", daemon=True).start()

    def build(self) -> None:
        """Build now, in this thread (after ``queue``)."""
        assert self.builder is not None
        try:
            service = self.builder()
        except Exception as exc:
            from neuralsearch.data.corpus import CorpusError
            from neuralsearch.settings import SettingsError

            if isinstance(exc, SettingsError):
                reason = "invalid settings: " + "; ".join(exc.problems)
            elif isinstance(exc, CorpusError):
                reason = f"corpus error: {exc}"
            else:
                reason = repr(exc)
            logger.exception("search service failed to start: %s", reason)
            with self._lock:
                self.status = "failed"
                self.error = reason
            return
        with self._lock:
            self.service = service
            self.status = "ready"
            self.ready_at = time.time()
        logger.info("search service ready in %.1f s", self.ready_at - (self.started_at or 0.0))

    def get(self) -> SearchService:
        """The service, or a 503 that says why it is not there yet."""
        if self.status == "ready" and self.service is not None:
            return self.service
        if self.status == "idle":
            self.start()  # lifespan did not run (for example a bare TestClient)
        if self.status == "starting":
            raise HTTPException(
                status_code=503,
                detail="search service is starting; retry shortly",
                headers={"Retry-After": "10"},
            )
        if self.status == "failed":
            raise HTTPException(status_code=503, detail=f"search service failed: {self.error}")
        raise HTTPException(status_code=503, detail="search service is not initialised")

    def describe(self) -> dict[str, Any]:
        info: dict[str, Any] = {"status": "ok" if self.status == "ready" else self.status}
        if self.status == "starting" and self.started_at is not None:
            info["starting_for_s"] = round(time.time() - self.started_at, 1)
        if self.status == "failed":
            info["error"] = self.error
        return info


def _default_builder() -> SearchService:
    from neuralsearch.api.bootstrap import build_service

    return build_service()


def create_app(
    service: SearchService | None = None,
    bootstrap: bool = True,
    security: SecuritySettings | None = None,
    builder: Callable[[], SearchService] | None = None,
    collections: Mapping[str, SearchService | Callable[[], SearchService]] | None = None,
    collection_keys: Mapping[str, frozenset[str]] | None = None,
) -> FastAPI:
    """Build the app.

    With ``bootstrap`` the service is built in the background as the app starts,
    so the process answers ``/health/live`` at once and ``/health/ready`` turns
    200 when search works. Pass ``service`` to inject a ready stub, ``builder``
    to replace the default build, and ``security`` to override the
    environment's access settings (all used by the tests). ``collections``
    adds named collections (a ready service or a builder each) and
    ``collection_keys`` limits who may use them; by default both come from
    ``NEURALSEARCH_COLLECTIONS`` and ``NEURALSEARCH_COLLECTION_KEYS_FILE``.
    """

    holder = ServiceHolder(service, builder or (_default_builder if bootstrap else None))
    holders: dict[str, ServiceHolder] = {DEFAULT: holder}
    if collections is None and bootstrap and cfg.value("NEURALSEARCH_COLLECTIONS"):
        collections = {
            name: collection_builder(name, source)
            for name, source in discover(cfg.value("NEURALSEARCH_COLLECTIONS")).items()
        }
    for name, item in (collections or {}).items():
        if isinstance(item, SearchService):
            holders[name] = ServiceHolder(item, None)
        else:
            holders[name] = ServiceHolder(None, item)
    if collection_keys is None and cfg.value("NEURALSEARCH_COLLECTION_KEYS_FILE"):
        collection_keys = read_collection_keys(cfg.value("NEURALSEARCH_COLLECTION_KEYS_FILE"))
    registry = CollectionRegistry(holders, collection_keys)
    try:
        guard = Guard(security)
    except cfg.SettingsError:
        cfg.check()  # an access setting is bad: report every bad setting, not just it
        raise
    if registry.keys:
        # Collection keys are API keys too, so listing one is enough to use it.
        extra = frozenset().union(*registry.keys.values())
        guard = Guard(dataclasses.replace(guard.settings, api_keys=guard.settings.api_keys | extra))
    http_metrics = HttpMetrics()

    def key_matcher(request: Request) -> Callable[[frozenset[str]], bool]:
        presented = _presented_key(request) or ""
        admin = guard.settings.admin_keys
        return lambda keys: _matches(presented, keys | admin)

    def service_for(request: Request, name: str = DEFAULT) -> SearchService:
        """The ready service of collection ``name`` for this caller (404 / 503 if not)."""
        return registry.get(name, key_matcher(request))

    def get_service() -> SearchService:
        return holder.get()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if bootstrap:  # the served app; tests that inject a service keep pytest's logging
            configure_logging()
        if not cfg.value("NEURALSEARCH_LAZY_START"):
            registry.start()
        yield

    app = FastAPI(
        title="NeuralSearch",
        version=__version__,
        description="Lexical, dense, hybrid, reranked and graph retrieval over one corpus.",
        lifespan=lifespan,
    )
    app.state.get_service = get_service
    app.state.service_holder = holder
    app.state.collections = registry
    app.state.guard = guard
    app.state.http_metrics = http_metrics
    if guard.settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(guard.settings.cors_origins),
            allow_methods=["GET", "POST", "PUT", "DELETE"],
            allow_headers=[
                "Content-Type",
                "Authorization",
                "X-API-Key",
                "traceparent",
                "tracestate",
            ],
            max_age=600,
        )
    # Added last, so it is outermost: every response, including 401/429/503 and
    # CORS preflights, gets a request id, an access log line and a metrics sample.
    app.add_middleware(RequestContext, metrics=http_metrics)

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Overview for people: build state, counters and loaded modes."""
        info = {
            **holder.describe(),
            "version": __version__,
            "auth": "api-key" if guard.settings.auth_enabled else "none",
        }
        if len(registry.holders) > 1:
            info["collections"] = registry.describe()
        if holder.service is None:
            return {**info, "modes": []}
        return {**info, **holder.service.snapshot()}

    @app.get("/health/live")
    def live() -> dict[str, str]:
        """Liveness: the process answers. Never depends on the index build."""
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready() -> JSONResponse:
        """Readiness: 200 only once searches can be served; 503 with the reason otherwise."""
        info = holder.describe()
        if len(registry.holders) == 1:
            return JSONResponse(info, status_code=200 if holder.status == "ready" else 503)
        info["collections"] = {name: entry["status"] for name, entry in registry.describe().items()}
        if not registry.ready and info["status"] == "ok":
            info["status"] = "starting"
        return JSONResponse(info, status_code=200 if registry.ready else 503)

    # Every route below needs an API key when keys are configured, counts against
    # the caller's rate limit, and runs its blocking work through the guard's
    # concurrency and time limits.
    protected = APIRouter(dependencies=[Depends(guard)])

    @protected.get("/modes")
    async def modes(http: Request, collection: str = collection_query()) -> dict[str, list[str]]:
        service = await guard.run(lambda: service_for(http, collection))
        return {"available": list(MODES), "loaded": service.modes}

    @protected.get("/collections")
    async def list_collections(http: Request) -> dict[str, Any]:
        """The collections this caller may use, with build state and size."""
        matches = key_matcher(http)
        names = [n for n in registry.names if registry.allowed(n, matches)]
        return {"collections": registry.describe(names)}

    @protected.post("/search")
    async def search(request: SearchRequest, http: Request) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            return service_for(http, request.collection).search(
                request.query,
                mode=request.mode,
                k=request.k,
                offset=request.offset,
                filters=request.filters,
                highlights=request.highlights,
            )

        try:
            return await guard.run(work)
        except (KeyError, ValueError) as exc:
            detail = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            raise HTTPException(status_code=400, detail=str(detail)) from exc

    @protected.post("/search/batch")
    async def search_batch(request: BatchSearchRequest, http: Request) -> dict[str, Any]:
        """Run several searches concurrently; concurrency is capped by MAX_CONCURRENCY."""
        service = await guard.run(lambda: service_for(http, request.collection))

        async def one(item: BatchSearchItem) -> dict[str, Any]:
            def work(batch_item: BatchSearchItem) -> dict[str, Any]:
                return service.search(
                    batch_item.query,
                    mode=batch_item.mode,
                    k=batch_item.k,
                    offset=batch_item.offset,
                    filters=batch_item.filters,
                    highlights=batch_item.highlights,
                )

            try:
                return await guard.run(work, item)
            except (KeyError, ValueError) as exc:
                detail = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
                raise HTTPException(status_code=400, detail=str(detail)) from exc

        results = await asyncio.gather(*(one(item) for item in request.queries))
        return {"collection": request.collection, "results": results}

    @protected.post("/compare")
    async def compare(request: CompareRequest, http: Request) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            return service_for(http, request.collection).compare(
                request.query, k=request.k, modes=request.modes
            )

        try:
            return await guard.run(work)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @protected.get("/explain")
    async def explain(
        http: Request,
        query: str = Query(min_length=1, max_length=1000),
        doc_id: str | None = Query(default=None, max_length=512),
        k: int = Query(default=10, ge=1, le=50),
        collection: str = collection_query(),
    ) -> dict[str, Any]:
        return await guard.run(
            lambda: service_for(http, collection).explain(query, doc_id=doc_id, k=k)
        )

    @protected.post("/answer")
    async def answer(request: AnswerRequest, http: Request) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            return service_for(http, request.collection).answer(
                request.query, mode=request.mode, k=request.k
            )

        try:
            return await guard.run(work)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @protected.post("/answer/stream")
    async def answer_stream(request: StreamAnswerRequest, http: Request) -> StreamingResponse:
        """Stream the answer text as Server-Sent Events, one chunk per event.

        Each event is a fragment of the answer; the final event is
        ``data: [DONE]``. Metadata (coverage, citations, method, latency) is
        sent as the first event wrapped in JSON with a ``__meta__`` key.
        Errors (unknown mode, timeout) are answered before streaming starts, so
        they keep their normal HTTP status instead of breaking the event stream.
        """
        try:
            result = await guard.run(
                lambda: service_for(http, request.collection).answer(
                    request.query, mode=request.mode, k=request.k
                )
            )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        meta = {
            "__meta__": {
                "method": result["method"],
                "coverage": result["coverage"],
                "cited": result["cited"],
                "latency_ms": result["latency_ms"],
                "insufficient": result["insufficient_evidence"],
            }
        }

        async def _event_generator() -> AsyncIterator[str]:
            yield f"data: {json.dumps(meta)}\n\n"
            text = result["answer"]
            for i in range(0, len(text), 40):
                # Every line of an SSE event needs its own ``data:`` prefix or a
                # newline inside the answer would end the event early.
                lines = text[i : i + 40].split("\n")
                yield "".join(f"data: {line}\n" for line in lines) + "\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_event_generator(), media_type="text/event-stream")

    @protected.post("/conversation/answer")
    async def conversation_answer(request: ConversationRequest, http: Request) -> dict[str, Any]:
        """Answer within a stateful conversation session.

        Previous turns are used as context, so follow-up questions can refer to
        earlier answers. Returns the answer plus the session id and turn index.
        """
        service = await guard.run(lambda: service_for(http, request.collection))

        def work() -> dict[str, Any]:
            turn = service.conversation.answer(
                request.session_id, request.query, mode=request.mode, k=request.k
            )
            return {
                "session_id": request.session_id,
                "turn_index": turn.index,
                "query": turn.question,
                "answer": turn.answer.answer,
                "method": turn.answer.method,
                "coverage": turn.answer.coverage,
                "cited": turn.answer.cited,
                "latency_ms": turn.answer.latency_ms,
                "insufficient": turn.answer.insufficient,
                "evidence": [e.as_dict() for e in turn.answer.evidence],
                "notes": turn.answer.notes,
            }

        try:
            return await guard.run(work)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @protected.get("/conversation/{session_id}/history")
    async def conversation_history(
        session_id: str, http: Request, collection: str = collection_query()
    ) -> dict[str, Any]:
        """List the recent turns of a conversation session."""
        service = await guard.run(lambda: service_for(http, collection))
        history = service.conversation.history(session_id)
        if history is None:
            raise HTTPException(status_code=404, detail=f"no session {session_id!r}")
        return {
            "session_id": session_id,
            "turns": [
                {
                    "turn_index": t.index,
                    "question": t.question,
                    "answer": t.answer.answer,
                    "method": t.answer.method,
                    "cited": t.answer.cited,
                }
                for t in history
            ],
        }

    @protected.delete("/conversation/{session_id}")
    async def conversation_delete(
        session_id: str, http: Request, collection: str = collection_query()
    ) -> dict[str, Any]:
        """Delete a conversation session."""
        service = await guard.run(lambda: service_for(http, collection))
        removed = service.conversation.delete(session_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"no session {session_id!r}")
        return {"deleted": session_id}

    @protected.get("/communities")
    async def communities(
        http: Request,
        limit: int = Query(default=10, ge=1, le=20),
        collection: str = collection_query(),
    ) -> dict[str, Any]:
        try:
            found = await guard.run(lambda: service_for(http, collection).communities(limit=limit))
        except KeyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"communities": found}

    @protected.get("/documents/{doc_id:path}")
    async def get_document(
        doc_id: str, http: Request, collection: str = collection_query()
    ) -> dict[str, Any]:
        try:
            found = await guard.run(lambda: service_for(http, collection).get_document(doc_id))
        except DocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if found is None:
            raise HTTPException(status_code=404, detail=f"no document {doc_id!r}")
        return found

    app.include_router(protected)

    # Document changes need a key that may write (see NEURALSEARCH_ADMIN_KEYS).
    writes = APIRouter(dependencies=[Depends(guard.write_access)])

    @writes.post("/documents")
    async def add_documents(request: DocumentsRequest, http: Request) -> dict[str, Any]:
        """Add documents, or replace those whose id already exists."""
        docs = [
            NewDocument(id=d.id, text=d.text, title=d.title, metadata=d.metadata)
            for d in request.documents
        ]
        try:
            return await guard.run(
                lambda: service_for(http, request.collection).add_documents(docs),
                timeout_s=guard.settings.write_timeout_s,
            )
        except DocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @writes.delete("/documents/{doc_id:path}")
    async def delete_document(
        doc_id: str, http: Request, collection: str = collection_query()
    ) -> dict[str, Any]:
        try:
            removed = await guard.run(
                lambda: service_for(http, collection).delete_document(doc_id),
                timeout_s=guard.settings.write_timeout_s,
            )
        except DocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not removed:
            raise HTTPException(status_code=404, detail=f"no document {doc_id!r}")
        return {"deleted": doc_id, "passages": removed}

    app.include_router(writes)

    @app.get(
        "/metrics",
        response_class=PlainTextResponse,
        dependencies=[Depends(guard.metrics_access)],
    )
    def metrics() -> str:
        """HTTP metrics always; search metrics once the service is ready.

        Never a 503: a scrape during start-up still shows the build state, so
        an alert can tell "starting" from "down".
        """
        lines = http_metrics.render()
        lines += [
            "# HELP neuralsearch_service_state 1 for the service's current build state.",
            "# TYPE neuralsearch_service_state gauge",
        ]
        for state in ("starting", "ready", "failed"):
            lines.append(
                f'neuralsearch_service_state{{state="{state}"}} {int(holder.status == state)}'
            )
        if len(registry.holders) > 1:
            lines += [
                "# HELP neuralsearch_collection_ready 1 when the collection can serve searches.",
                "# TYPE neuralsearch_collection_ready gauge",
            ]
            for name in registry.names:
                ready_now = int(registry.holders[name].status == "ready")
                lines.append(f'neuralsearch_collection_ready{{collection="{name}"}} {ready_now}')
        text = "\n".join(lines) + "\n"
        if holder.status == "ready" and holder.service is not None:
            text += holder.service.prometheus()
        return text

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    return app


app = create_app(bootstrap=True)
