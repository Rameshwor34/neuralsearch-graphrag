"""Search results: titles, metadata, filters, pages and highlights."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("networkx")

from fastapi.testclient import TestClient

from neuralsearch.api import bootstrap
from neuralsearch.api.main import create_app
from neuralsearch.api.results import check_filters, highlight, matches, parent_id
from neuralsearch.api.security import SecuritySettings
from neuralsearch.api.service import MAX_WINDOW, SearchService
from neuralsearch.api.store import LiveIndex, NewDocument
from neuralsearch.data.corpus import load_documents
from neuralsearch.lexical.retriever import BM25Retriever


# ------------------------------------------------------------------ helpers
def test_parent_id():
    assert parent_id("guide.md#3") == "guide.md"
    assert parent_id("guide.md") == "guide.md"
    assert parent_id("issue#tag") == "issue#tag"
    assert parent_id("#4") == "#4"


def test_highlight_marks_query_words_and_their_forms():
    text = "Refunds are paid to the original card. A refunded order ships nothing back."
    [snippet] = highlight(text, "how are refunds paid", width=400)
    marked = [snippet["text"][a:b] for a, b in snippet["spans"]]
    assert marked == ["Refunds", "paid", "refunded"]  # "are" and "how" are too common
    assert snippet["start"] == 0


def test_highlight_picks_the_densest_windows_and_snaps_to_words():
    filler = "lorem ipsum dolor sit amet " * 20
    text = filler + "kettle warranty covers the kettle " + filler + "warranty again"
    snippets = highlight(text, "kettle warranty", width=60, max_snippets=2)
    assert len(snippets) == 2
    first = snippets[0]
    assert "kettle warranty" in first["text"]
    assert first["text"] == text[first["start"] : first["start"] + len(first["text"])]
    assert not first["text"][0].isspace() and text[first["start"] - 1] == " "
    assert snippets[0]["start"] < snippets[1]["start"]


def test_highlight_without_matches_is_empty():
    assert highlight("nothing relevant here", "kettle") == []
    assert highlight("anything", "the of and") == []


def test_matches_and_filter_checks():
    fields = {"document_id": "a", "lang": "EN", "year": 2024, "tags": ["x", "y"], "draft": False}
    assert matches(fields, {"lang": "en"})
    assert matches(fields, {"year": [2023, 2024]})
    assert matches(fields, {"tags": "y"})
    assert matches(fields, {"draft": False})
    assert not matches(fields, {"draft": 0})  # booleans only match booleans
    assert not matches(fields, {"missing": "x"})
    assert not matches(fields, {"lang": "de"})
    with pytest.raises(ValueError, match="empty list"):
        check_filters({"lang": []})
    with pytest.raises(ValueError, match="a value or a list"):
        check_filters({"lang": {"nested": 1}})


# ------------------------------------------------------------------ service
def keyword_service(n=30, info=None):
    ids = [f"doc{i}#{part}" for i in range(n // 3) for part in range(3)]
    texts = {
        pid: f"kettle manual part {pid} " + "kettle " * (n - idx) for idx, pid in enumerate(ids)
    }
    bm25 = BM25Retriever(ids, [texts[i] for i in ids])
    return SearchService(ids, texts, {"bm25": bm25}, passage_info=info)


def test_results_carry_document_title_and_metadata():
    info = {"doc0#0": {"title": "Kettle manual", "source": "manuals/kettle.pdf"}}
    service = keyword_service(info=info)
    results = service.search("kettle manual", mode="bm25", k=30)["results"]
    top = next(r for r in results if r["doc_id"] == "doc0#0")
    assert top["document_id"] == "doc0"
    assert top["title"] == "Kettle manual"
    assert top["metadata"] == {"source": "manuals/kettle.pdf"}
    assert top["highlights"][0]["spans"]


def test_pages_follow_each_other_without_gaps():
    service = keyword_service()
    whole = [r["doc_id"] for r in service.search("kettle", mode="bm25", k=12)["results"]]
    first = service.search("kettle", mode="bm25", k=5)
    second = service.search("kettle", mode="bm25", k=5, offset=first["next_offset"])
    assert [r["rank"] for r in second["results"]] == [6, 7, 8, 9, 10]
    assert [r["doc_id"] for r in first["results"] + second["results"]] == whole[:10]
    last = service.search("kettle", mode="bm25", k=10, offset=25)
    assert len(last["results"]) == 5 and last["next_offset"] is None


def test_window_limit_is_enforced():
    service = keyword_service()
    with pytest.raises(ValueError, match="at most"):
        service.search("kettle", mode="bm25", k=10, offset=MAX_WINDOW)


def test_filters_keep_matching_documents_and_count_candidates():
    service = keyword_service()
    out = service.search("kettle", mode="bm25", k=10, filters={"document_id": ["doc2", "doc5"]})
    assert {r["document_id"] for r in out["results"]} == {"doc2", "doc5"}
    assert len(out["results"]) == 6
    assert out["candidates"] == 30 and out["next_offset"] is None


def live_service():
    texts = {"d1": "Aspirin reduces the risk of heart attack."}
    ids = list(texts)
    bm25 = BM25Retriever(ids, [texts[i] for i in ids])
    live = LiveIndex(texts=texts, corpus_ids=ids, bm25=bm25)
    return SearchService(ids, texts, {"bm25": bm25}, live=live)


def test_filters_match_metadata_of_added_documents():
    service = live_service()
    service.add_documents(
        [
            NewDocument(
                id="k1",
                title="Kettle FAQ",
                text="kettle warranty two years",
                metadata={"lang": "en", "product": "kettle"},
            ),
            NewDocument(
                id="k2",
                title="Wasserkocher",
                text="kettle warranty zwei Jahre",
                metadata={"lang": "de", "product": "kettle"},
            ),
        ]
    )
    out = service.search("kettle warranty", mode="bm25", k=5, filters={"lang": "DE"})
    assert [r["document_id"] for r in out["results"]] == ["k2"]
    assert out["results"][0]["title"] == "Wasserkocher"
    assert out["results"][0]["metadata"] == {"lang": "de", "product": "kettle"}
    service.delete_document("k2")
    assert (
        service.search("kettle warranty", mode="bm25", k=5, filters={"lang": "de"})["results"] == []
    )


# ---------------------------------------------------------------------- API
@pytest.fixture
def client():
    app = create_app(service=keyword_service(), bootstrap=False, security=SecuritySettings())
    return TestClient(app)


def test_api_search_takes_offset_filters_and_highlights(client):
    response = client.post(
        "/search",
        json={
            "query": "kettle",
            "mode": "bm25",
            "k": 2,
            "offset": 2,
            "filters": {"document_id": "doc1"},
            "highlights": False,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert [r["rank"] for r in body["results"]] == [3]
    assert "highlights" not in body["results"][0]
    assert body["filters"] == {"document_id": "doc1"}


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"offset": 995, "k": 10}, 422),
        ({"filters": {"lang": {"nested": 1}}}, 422),
        ({"filters": {"lang": []}}, 400),
        ({"mode": "splade"}, 400),
    ],
)
def test_api_rejects_bad_pages_and_filters(client, payload, status):
    response = client.post("/search", json={"query": "kettle", "mode": "bm25", **payload})
    assert response.status_code == status, response.text


# ----------------------------------------------------------------- corpus
def test_folder_corpus_records_the_source_file(tmp_path):
    (tmp_path / "policies").mkdir()
    (tmp_path / "policies" / "refunds.md").write_text("Refunds take 14 days.")
    (tmp_path / "faq.csv").write_text("id,title,text\nw,Warranty,Two years on kettles.\n")
    dataset = load_documents(tmp_path)
    assert dataset.corpus["policies/refunds.md"]["source"] == "policies/refunds.md"
    assert dataset.corpus["w"]["source"] == "faq.csv"

    runner = SimpleNamespace(doc_ids=list(dataset.corpus), dataset=dataset)
    info = bootstrap.passage_info(runner)
    assert info["w"] == {"title": "Warranty", "source": "faq.csv"}
    assert info["policies/refunds.md"]["title"] == "refunds"
