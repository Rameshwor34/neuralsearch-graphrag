"""FastAPI application: /search, /explain, /health, /metrics and the demo UI."""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from neuralsearch.api.security import Guard, SecuritySettings
from neuralsearch.api.service import MODES, SearchService

STATIC_DIR = Path(__file__).resolve().parent / "static"
_service_lock = threading.Lock()


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    mode: str = Field(default="hybrid")
    k: int = Field(default=10, ge=1, le=100)


class CompareRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=50)
    modes: list[str] | None = Field(default=None, max_length=len(MODES))


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    mode: str | None = None
    k: int = Field(default=20, ge=1, le=100)


def create_app(
    service: SearchService | None = None,
    bootstrap: bool = True,
    security: SecuritySettings | None = None,
) -> FastAPI:
    """Build the app.

    Pass ``service`` to inject a stub and ``security`` to override the
    environment's access settings (both used by the tests).
    """

    state: dict[str, Any] = {"service": service}
    guard = Guard(security)

    def get_service() -> SearchService:
        service = state["service"]
        if service is not None:
            return service  # type: ignore[no-any-return]
        if not bootstrap:
            raise HTTPException(status_code=503, detail="search service is not initialised")
        with _service_lock:
            if state["service"] is None:
                from neuralsearch.api.bootstrap import build_service
                from neuralsearch.data.corpus import CorpusError

                try:
                    state["service"] = build_service()
                except CorpusError as exc:
                    # A bad NEURALSEARCH_CORPUS is a setup problem the operator
                    # must see, not a generic 500.
                    raise HTTPException(status_code=503, detail=f"corpus error: {exc}") from exc
        service = state["service"]
        if service is None:  # pragma: no cover - defensive
            raise HTTPException(status_code=503, detail="search service failed to start")
        return service  # type: ignore[no-any-return]

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield

    app = FastAPI(
        title="NeuralSearch",
        version="1.0.0",
        description="Lexical, dense, hybrid, reranked and graph retrieval over one corpus.",
        lifespan=lifespan,
    )
    app.state.get_service = get_service
    app.state.guard = guard
    if guard.settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(guard.settings.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "Authorization", "X-API-Key"],
            max_age=600,
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        auth = {"auth": "api-key" if guard.settings.auth_enabled else "none"}
        if state["service"] is None:
            return {"status": "cold", "modes": [], **auth}
        return {"status": "ok", **state["service"].snapshot(), **auth}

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
            return get_service().search(request.query, mode=request.mode, k=request.k)

        try:
            return await guard.run(work)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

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

    app.include_router(protected)

    @app.get(
        "/metrics",
        response_class=PlainTextResponse,
        dependencies=[Depends(guard.metrics_access)],
    )
    def metrics() -> str:
        return get_service().prometheus()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    return app


app = create_app(bootstrap=True)
