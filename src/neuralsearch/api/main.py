"""FastAPI application: /search, /explain, /health, /metrics and the demo UI."""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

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
    modes: list[str] | None = None


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    mode: str | None = None
    k: int = Field(default=20, ge=1, le=100)


def create_app(service: SearchService | None = None, bootstrap: bool = True) -> FastAPI:
    """Build the app. Pass ``service`` to inject a stub (used by the tests)."""

    state: dict[str, Any] = {"service": service}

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

    @app.get("/health")
    def health() -> dict[str, Any]:
        if state["service"] is None:
            return {"status": "cold", "modes": []}
        return {"status": "ok", **state["service"].snapshot()}

    @app.get("/modes")
    def modes() -> dict[str, list[str]]:
        return {"available": list(MODES), "loaded": get_service().modes}

    @app.post("/search")
    def search(request: SearchRequest) -> dict[str, Any]:
        service = get_service()
        try:
            return service.search(request.query, mode=request.mode, k=request.k)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/compare")
    def compare(request: CompareRequest) -> dict[str, Any]:
        return get_service().compare(request.query, k=request.k, modes=request.modes)

    @app.get("/explain")
    def explain(
        query: str = Query(min_length=1),
        doc_id: str | None = None,
        k: int = Query(default=10, ge=1, le=50),
    ) -> dict[str, Any]:
        return get_service().explain(query, doc_id=doc_id, k=k)

    @app.post("/answer")
    def answer(request: AnswerRequest) -> dict[str, Any]:
        try:
            return get_service().answer(request.query, mode=request.mode, k=request.k)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/communities")
    def communities(limit: int = Query(default=10, ge=1, le=20)) -> dict[str, Any]:
        try:
            return {"communities": get_service().communities(limit=limit)}
        except KeyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return get_service().prometheus()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    return app


app = create_app(bootstrap=True)
