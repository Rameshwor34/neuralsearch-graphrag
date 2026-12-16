"""FastAPI application: /search, /explain, /health, /metrics and the demo UI."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, model_validator

from neuralsearch import __version__
from neuralsearch import settings as cfg
from neuralsearch.api.observability import HttpMetrics, RequestContext, configure_logging
from neuralsearch.api.security import Guard, SecuritySettings
from neuralsearch.api.service import MAX_WINDOW, MODES, SearchService
from neuralsearch.api.store import MAX_TEXT_CHARS, DocumentError, NewDocument

STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger("neuralsearch.api")


FilterValue = str | int | float | bool | None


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

    @model_validator(mode="after")
    def _window(self) -> SearchRequest:
        if self.offset + self.k > MAX_WINDOW:
            raise ValueError(f"offset + k must be at most {MAX_WINDOW}")
        return self


class CompareRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=50)
    modes: list[str] | None = Field(default=None, max_length=len(MODES))


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    mode: str | None = None
    k: int = Field(default=20, ge=1, le=100)


class DocumentIn(BaseModel):
    id: str = Field(min_length=1, max_length=256)
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    title: str = Field(default="", max_length=1000)
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class DocumentsRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=256)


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

    def start(self) -> None:
        """Start the build in a daemon thread; a no-op after the first call."""
        with self._lock:
            if self.status != "idle":
                return
            self.status = "starting"
            self.started_at = time.time()
        threading.Thread(target=self._build, name="neuralsearch-build", daemon=True).start()

    def _build(self) -> None:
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
) -> FastAPI:
    """Build the app.

    With ``bootstrap`` the service is built in the background as the app starts,
    so the process answers ``/health/live`` at once and ``/health/ready`` turns
    200 when search works. Pass ``service`` to inject a ready stub, ``builder``
    to replace the default build, and ``security`` to override the
    environment's access settings (all used by the tests).
    """

    holder = ServiceHolder(service, builder or (_default_builder if bootstrap else None))
    try:
        guard = Guard(security)
    except cfg.SettingsError:
        cfg.check()  # an access setting is bad: report every bad setting, not just it
        raise
    http_metrics = HttpMetrics()
    get_service = holder.get

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if bootstrap:  # the served app; tests that inject a service keep pytest's logging
            configure_logging()
        if not cfg.value("NEURALSEARCH_LAZY_START"):
            holder.start()
        yield

    app = FastAPI(
        title="NeuralSearch",
        version=__version__,
        description="Lexical, dense, hybrid, reranked and graph retrieval over one corpus.",
        lifespan=lifespan,
    )
    app.state.get_service = get_service
    app.state.service_holder = holder
    app.state.guard = guard
    app.state.http_metrics = http_metrics
    if guard.settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(guard.settings.cors_origins),
            allow_methods=["GET", "POST", "PUT", "DELETE"],
            allow_headers=["Content-Type", "Authorization", "X-API-Key"],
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
        return JSONResponse(info, status_code=200 if holder.status == "ready" else 503)

    # Every route below needs an API key when keys are configured, counts against
    # the caller's rate limit, and runs its blocking work through the guard's
    # concurrency and time limits.
    protected = APIRouter(dependencies=[Depends(guard)])

    @protected.get("/modes")
    async def modes() -> dict[str, list[str]]:
        service = await guard.run(get_service)
        return {"available": list(MODES), "loaded": service.modes}

    @protected.post("/search")
    async def search(request: SearchRequest) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            return get_service().search(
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

    @protected.post("/compare")
    async def compare(request: CompareRequest) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            return get_service().compare(request.query, k=request.k, modes=request.modes)

        try:
            return await guard.run(work)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @protected.get("/explain")
    async def explain(
        query: str = Query(min_length=1, max_length=1000),
        doc_id: str | None = Query(default=None, max_length=512),
        k: int = Query(default=10, ge=1, le=50),
    ) -> dict[str, Any]:
        return await guard.run(lambda: get_service().explain(query, doc_id=doc_id, k=k))

    @protected.post("/answer")
    async def answer(request: AnswerRequest) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            return get_service().answer(request.query, mode=request.mode, k=request.k)

        try:
            return await guard.run(work)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @protected.get("/communities")
    async def communities(limit: int = Query(default=10, ge=1, le=20)) -> dict[str, Any]:
        try:
            found = await guard.run(lambda: get_service().communities(limit=limit))
        except KeyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"communities": found}

    @protected.get("/documents/{doc_id:path}")
    async def get_document(doc_id: str) -> dict[str, Any]:
        try:
            found = await guard.run(lambda: get_service().get_document(doc_id))
        except DocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if found is None:
            raise HTTPException(status_code=404, detail=f"no document {doc_id!r}")
        return found

    app.include_router(protected)

    # Document changes need a key that may write (see NEURALSEARCH_ADMIN_KEYS).
    writes = APIRouter(dependencies=[Depends(guard.write_access)])

    @writes.post("/documents")
    async def add_documents(request: DocumentsRequest) -> dict[str, Any]:
        """Add documents, or replace those whose id already exists."""
        docs = [
            NewDocument(id=d.id, text=d.text, title=d.title, metadata=d.metadata)
            for d in request.documents
        ]
        try:
            return await guard.run(
                lambda: get_service().add_documents(docs),
                timeout_s=guard.settings.write_timeout_s,
            )
        except DocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @writes.delete("/documents/{doc_id:path}")
    async def delete_document(doc_id: str) -> dict[str, Any]:
        try:
            removed = await guard.run(
                lambda: get_service().delete_document(doc_id),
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
        text = "\n".join(lines) + "\n"
        if holder.status == "ready" and holder.service is not None:
            text += holder.service.prometheus()
        return text

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    return app


app = create_app(bootstrap=True)
