"""Named collections: discovery, access per key, routing and start-up."""

from __future__ import annotations

import sys
import threading
import types

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from neuralsearch.api.collections import (
    CollectionError,
    CollectionRegistry,
    collection_builder,
    discover,
    read_collection_keys,
)
from neuralsearch.api.main import ServiceHolder, create_app
from neuralsearch.api.security import SecuritySettings
from neuralsearch.api.service import SearchService
from neuralsearch.api.store import LiveIndex
from neuralsearch.data.corpus import chunk_words
from neuralsearch.lexical.retriever import BM25Retriever


def writable(texts: dict[str, str], name: str) -> SearchService:
    """A BM25-only service that accepts document changes, kept in memory."""
    texts = dict(texts)
    ids = list(texts)
    bm25 = BM25Retriever(ids, [texts[i] for i in ids])
    live = LiveIndex(
        texts=texts,
        corpus_ids=list(ids),
        bm25=bm25,
        dense=None,
        graph=None,
        encode=None,
        encoder_name="",
        chunk=lambda text: chunk_words(text, max_words=50, overlap=5),
        chunk_signature="words:50/5",
        store=None,
    )
    return SearchService(
        corpus_ids=ids,
        texts=texts,
        retrievers={"bm25": bm25},
        corpus_name=name,
        live=live,
    )


MAIN = {"m1": "aspirin lowers the risk of heart attack", "m2": "statins lower cholesterol"}
ACME = {"a1": "the acme kettle has a two year warranty", "a2": "acme toasters ship in a week"}
GLOBEX = {"g1": "globex refunds arrive within five days"}


def make_client(keys=None, **security) -> TestClient:
    app = create_app(
        service=writable(MAIN, "main"),
        bootstrap=False,
        collections={"acme": writable(ACME, "acme"), "globex": writable(GLOBEX, "globex")},
        collection_keys=keys,
        security=SecuritySettings(**security),
    )
    return TestClient(app)


def top(client, query, collection=None, headers=None):
    body = {"query": query, "mode": "bm25", "k": 3}
    if collection:
        body["collection"] = collection
    response = client.post("/search", json=body, headers=headers or {})
    return response.status_code, [r["doc_id"] for r in response.json().get("results", [])]


# ------------------------------------------------------------ discovery
def test_discover_names_folders_and_files(tmp_path):
    (tmp_path / "acme").mkdir()
    (tmp_path / "acme" / "faq.md").write_text("hello")
    (tmp_path / "Globex Corp.jsonl").write_text("{}")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "notes.docx").write_text("ignored")
    found = discover(tmp_path)
    assert found == {"acme": tmp_path / "acme", "globex-corp": tmp_path / "Globex Corp.jsonl"}


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        (["default.jsonl"], "main corpus"),
        (["a.txt", "a.md"], "both make collection 'a'"),
        (["___.txt"], "usable collection name"),
    ],
)
def test_discover_refuses_clashing_or_reserved_names(tmp_path, entries, message):
    for entry in entries:
        (tmp_path / entry).write_text("x")
    with pytest.raises(CollectionError, match=message):
        discover(tmp_path)


def test_discover_needs_a_folder(tmp_path):
    with pytest.raises(CollectionError, match="not a folder"):
        discover(tmp_path / "missing")


def test_collection_keys_file(tmp_path):
    file = tmp_path / "keys"
    file.write_text("# tenants\nacme k-acme-1\nacme k-acme-2  # second key\nglobex k-g\n")
    assert read_collection_keys(file) == {
        "acme": frozenset({"k-acme-1", "k-acme-2"}),
        "globex": frozenset({"k-g"}),
    }
    file.write_text("acme\n")
    with pytest.raises(CollectionError, match="line 1"):
        read_collection_keys(file)


def test_registry_checks_its_collections():
    with pytest.raises(ValueError, match="default"):
        CollectionRegistry({"acme": ServiceHolder(None, None)})
    holders = {"default": ServiceHolder(None, None)}
    with pytest.raises(CollectionError, match="do not exist: acme"):
        CollectionRegistry(holders, {"acme": frozenset({"k"})})


# ------------------------------------------------------------- routing
def test_each_collection_searches_only_its_own_documents():
    client = make_client()
    assert top(client, "aspirin") == (200, ["m1"])
    assert top(client, "kettle warranty", "acme") == (200, ["a1"])
    assert top(client, "kettle warranty") == (200, [])
    assert top(client, "refunds", "globex") == (200, ["g1"])


def test_unknown_or_malformed_collection_is_refused():
    client = make_client()
    assert top(client, "aspirin", "nope")[0] == 404
    assert top(client, "aspirin", "Bad Name")[0] == 422
    assert client.get("/modes", params={"collection": "nope"}).status_code == 404


def test_documents_go_to_the_named_collection():
    client = make_client(open_writes=True)
    doc = {"id": "a3", "text": "acme blenders come with a recipe book"}
    added = client.post("/documents", json={"documents": [doc], "collection": "acme"})
    assert added.status_code == 200, added.text
    assert top(client, "blenders recipe", "acme") == (200, ["a3"])
    assert top(client, "blenders recipe") == (200, [])
    got = client.get("/documents/a3", params={"collection": "acme"})
    assert got.status_code == 200 and "recipe" in got.json()["passages"][0]["text"]
    assert client.get("/documents/a3").status_code == 404
    deleted = client.delete("/documents/a3", params={"collection": "acme"})
    assert deleted.status_code == 200
    assert top(client, "blenders recipe", "acme") == (200, [])


def test_collections_are_listed_with_their_size():
    client = make_client()
    body = client.get("/collections").json()["collections"]
    assert list(body) == ["default", "acme", "globex"]
    assert body["acme"]["status"] == "ok" and body["acme"]["passages"] == 2
    health = client.get("/health").json()
    assert set(health["collections"]) == {"default", "acme", "globex"}
    assert client.get("/health/ready").status_code == 200
    metrics = client.get("/metrics").text
    assert 'neuralsearch_collection_ready{collection="acme"} 1' in metrics


# -------------------------------------------------------------- access
def test_keys_keep_tenants_apart():
    keys = {"acme": frozenset({"k-acme"})}
    client = make_client(
        keys=keys, api_keys=frozenset({"k-main"}), admin_keys=frozenset({"k-admin"})
    )
    acme = {"X-API-Key": "k-acme"}
    main = {"X-API-Key": "k-main"}
    admin = {"X-API-Key": "k-admin"}
    # A collection key is a valid key on its own.
    assert top(client, "kettle", "acme", acme) == (200, ["a1"])
    # Another key cannot see the collection, and cannot tell it exists.
    assert top(client, "kettle", "acme", main)[0] == 404
    assert "acme" not in client.get("/collections", headers=main).json()["collections"]
    assert "acme" in client.get("/collections", headers=acme).json()["collections"]
    # Admin keys reach every collection; unrestricted ones are open to all keys.
    assert top(client, "kettle", "acme", admin) == (200, ["a1"])
    assert top(client, "refunds", "globex", acme) == (200, ["g1"])
    assert top(client, "kettle", "acme")[0] == 401


# ------------------------------------------------------------- start-up
def test_collections_build_one_after_another_default_first():
    order: list[str] = []
    gate = threading.Event()

    def builder(name, texts):
        def build():
            order.append(name)
            if name == "default":
                gate.wait(5)
            return writable(texts, name)

        return build

    app = create_app(
        builder=builder("default", MAIN),
        collections={"acme": builder("acme", ACME)},
    )
    registry = app.state.collections
    registry.start()
    with TestClient(app) as client:
        assert client.get("/health/ready").status_code == 503
        assert top(client, "kettle", "acme")[0] == 503
        gate.set()
        for _ in range(200):
            if registry.ready:
                break
            threading.Event().wait(0.01)
        assert order == ["default", "acme"]
        assert client.get("/health/ready").status_code == 200
        assert top(client, "kettle", "acme") == (200, ["a1"])


def test_collection_builder_loads_the_folder(tmp_path, monkeypatch):
    (tmp_path / "faq.md").write_text("returns are free for thirty days")
    seen = {}

    def fake_build_service(dataset=None):
        seen["corpus"] = dataset
        return "service"

    monkeypatch.setattr("neuralsearch.api.bootstrap.build_service", fake_build_service)
    assert collection_builder("support", tmp_path)() == "service"
    corpus = seen["corpus"]
    assert corpus.name.startswith("support")
    assert "thirty days" in next(iter(corpus.corpus.values()))["text"]


def test_collections_from_settings(tmp_path, monkeypatch):
    folder = tmp_path / "collections"
    folder.mkdir()
    (folder / "acme.txt").write_text("acme kettles")
    keys = tmp_path / "keys"
    keys.write_text("acme k-acme\n")
    monkeypatch.setenv("NEURALSEARCH_COLLECTIONS", str(folder))
    monkeypatch.setenv("NEURALSEARCH_COLLECTION_KEYS_FILE", str(keys))
    app = create_app(builder=lambda: writable(MAIN, "main"))
    registry = app.state.collections
    assert registry.names == ["default", "acme"]
    assert registry.keys == {"acme": frozenset({"k-acme"})}
    assert "k-acme" in app.state.guard.settings.api_keys


def test_encoders_share_one_loaded_model(monkeypatch):
    from neuralsearch.dense import encoder as encoder_module

    loads = []

    class FakeModel:
        def __init__(self, name, device, revision):
            loads.append(name)

        def eval(self):
            return self

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setattr(encoder_module, "_MODELS", {})
    first = encoder_module.Encoder(device="cpu")
    second = encoder_module.Encoder(device="cpu")
    assert first.model is second.model
    assert len(loads) == 1
