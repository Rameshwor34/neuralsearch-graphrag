"""Browser smoke tests for the demo UI, driven by Playwright.

These run the real page in Chromium against an in-process server with a stub
service, so they need no model, no dataset and no network. They skip when
Playwright or its Chromium build is missing:

    python -m pip install playwright && python -m playwright install chromium
"""

from __future__ import annotations

import socket
import threading
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
sync_api = pytest.importorskip("playwright.sync_api")

import uvicorn  # noqa: E402

from neuralsearch.api.main import create_app  # noqa: E402
from neuralsearch.api.service import SearchService  # noqa: E402

CORPUS = {
    "d1": "aspirin reduces the risk of heart attack in adults",
    "d2": "statins lower cholesterol",
}


class StubRetriever:
    """Fixed ranking, so the page content is deterministic."""

    def __init__(self, name: str, ranking: list[tuple[str, float]]) -> None:
        self.name = name
        self.ranking = ranking

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        return self.ranking[:k]

    def stats(self) -> dict[str, str]:
        return {"backend": self.name}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def base_url():
    service = SearchService(
        corpus_ids=list(CORPUS),
        texts=CORPUS,
        retrievers={
            "bm25": StubRetriever("bm25", [("d1", 2.0), ("d2", 1.0)]),
            "dense": StubRetriever("dense", [("d2", 0.9), ("d1", 0.1)]),
            "hybrid": StubRetriever("hybrid", [("d1", 0.03), ("d2", 0.02)]),
        },
    )
    app = create_app(service=service, bootstrap=False)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "the test server did not start"
    yield f"http://127.0.0.1:{port}/"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def page(base_url):
    with sync_api.sync_playwright() as play:
        browser = play.chromium.launch()
        context = browser.new_context(viewport={"width": 1280, "height": 900})
        page = context.new_page()
        page.goto(base_url)
        page.wait_for_selector("#answer-meta:not(:empty)", timeout=15000)
        yield page
        context.close()
        browser.close()


def _ask(page, query: str) -> None:
    page.fill("#query", query)
    page.press("#query", "Enter")


def test_default_query_renders_an_answer_with_citations(page):
    assert "extractive" in page.inner_text("#answer-meta")
    # 80 %, not 100 %: the corpus says "reduces" and the query says "reduce",
    # and coverage compares literal word forms. See docs/EVALUATION.md.
    assert "coverage 80%" in page.inner_text("#answer-meta")
    assert "[1]" in page.inner_text("#answer-body")
    # The health chip must refresh after a successful query, not stay "cold start".
    assert "cold start" not in page.inner_text("#health").lower()


def test_citation_link_reaches_the_passage_it_names(page):
    page.click("#answer-body a[href='#cite-1']")
    page.wait_for_function("window.location.hash === '#cite-1'")
    box = page.evaluate(
        "() => { const r = document.getElementById('cite-1').getBoundingClientRect();"
        " return {top: r.top, bottom: r.bottom, height: window.innerHeight}; }"
    )
    assert box["bottom"] > 0 and box["top"] < box["height"], box
    assert page.inner_text("#cite-1").strip().startswith("[1] d1")


def test_refusal_case_shows_the_insufficient_badge(page):
    _ask(page, "penguins and glaciers in the arctic")
    page.wait_for_function(
        "() => document.getElementById('answer-meta').innerText.includes('insufficient')"
    )
    meta = page.inner_text("#answer-meta")
    assert "insufficient evidence" in meta
    assert "coverage 0%" in meta
    assert page.inner_text("#answer-body").startswith("No supporting evidence")


def test_empty_query_shows_a_readable_error_and_hides_the_old_answer(page):
    _ask(page, "   ")
    page.wait_for_function("() => document.getElementById('status').innerText.startsWith('Error:')")
    status = page.inner_text("#status")
    assert "query: String should have at least 1 character" in status
    assert "{" not in status, "the raw validation JSON leaked into the page"
    assert page.is_hidden("#answer-section")


def test_over_long_query_is_rejected_readably(page):
    _ask(page, "aspirin " * 200)
    page.wait_for_function(
        "() => document.getElementById('status').innerText.includes('at most 1000 characters')"
    )
    assert "{" not in page.inner_text("#status")


def test_communities_panel_reports_a_missing_graph(page):
    page.click("#comm")
    page.wait_for_selector("#communities-section:not(.hidden)", timeout=15000)
    text = page.inner_text("#communities-body")
    assert "No communities" in text or "unavailable" in text
