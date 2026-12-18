"""Adding, replacing and deleting documents at run time, and keeping them.

Uses real BM25, real vector indexes, a real entity graph and a small hashing
encoder in place of the neural one, so no model is downloaded.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("networkx")

from fastapi.testclient import TestClient

from neuralsearch.api.main import create_app
from neuralsearch.api.security import SecuritySettings
from neuralsearch.api.service import SearchService
from neuralsearch.api.store import DocumentStore, LiveIndex, NewDocument, RWLock
from neuralsearch.data.corpus import chunk_words
from neuralsearch.dense.backends import available_index_kinds, make_index
from neuralsearch.dense.retriever import DenseRetriever
from neuralsearch.graph.build import build_graph
from neuralsearch.graph.entities import EntityExtractor
from neuralsearch.graph.retriever import GraphRetriever
from neuralsearch.hybrid.retriever import HybridRetriever
from neuralsearch.lexical.retriever import BM25Retriever

DIM = 64
BASE = {
    "d1": "Aspirin reduces the risk of heart attack in older patients.",
    "d2": "Statins lower cholesterol levels in patients with heart disease.",
    "d3": "Metformin treats type 2 diabetes and improves insulin sensitivity.",
}


class HashEncoder:
    """Bag of hashed words: similar wording gives similar vectors."""

    name = "hash-64"
    device = "cpu"
    fp16 = False

    def __init__(self) -> None:
        self.calls = 0

    def _one(self, text: str) -> np.ndarray:
        vector = np.zeros(DIM, dtype=np.float32)
        for word in text.lower().split():
            word = word.strip(".,")
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        return vector

    def encode_passages(self, texts):
        self.calls += 1
        return np.stack([self._one(t) for t in texts])

    def encode_query(self, text):
        return self._one(text)


def build(tmp_path=None, encoder=None, index_kind="flat", name="hash-64", store=True):
    encoder = encoder or HashEncoder()
    texts = dict(BASE)
    ids = list(texts)
    bm25 = BM25Retriever(ids, [texts[i] for i in ids])
    dense = DenseRetriever(
        encoder, ids, encoder.encode_passages([texts[i] for i in ids]), index_kind
    )
    hybrid = HybridRetriever([bm25, dense])
    graph_obj = build_graph(texts, extractor=EntityExtractor(backend="regex"), progress=False)
    graph = GraphRetriever(graph_obj, hybrid, hops=2)
    live = LiveIndex(
        texts=texts,
        corpus_ids=list(ids),
        bm25=bm25,
        dense=dense,
        graph=graph_obj,
        encode=encoder.encode_passages,
        encoder_name=name,
        chunk=lambda text: chunk_words(text, max_words=12, overlap=2),
        chunk_signature="words:12/2",
        store=DocumentStore(tmp_path / "store") if (store and tmp_path is not None) else None,
    )
    service = SearchService(
        corpus_ids=ids,
        texts=texts,
        retrievers={"bm25": bm25, "dense": dense, "hybrid": hybrid, "graph": graph},
        graph=graph_obj,
        corpus_name="test",
        live=live,
    )
    return service, encoder


def ids_of(service, query, mode, k=10):
    return [r["doc_id"] for r in service.search(query, mode=mode, k=k)["results"]]


ALL_MODES = ("bm25", "dense", "hybrid", "graph")
KETTLE = NewDocument(
    id="kettle", title="Kettle warranty", text="Every kettle has a two year warranty"
)


# ------------------------------------------------------------- service level
def test_added_document_is_found_in_every_mode():
    service, _ = build()
    result = service.add_documents([KETTLE])
    assert result == {"added": 1, "replaced": 0, "passages": 1, "documents": 4}
    for mode in ALL_MODES:
        assert ids_of(service, "kettle warranty", mode)[0] == "kettle", mode
    assert service.snapshot()["documents"] == 4
    assert service.get_document("kettle")["passages"][0]["text"].startswith("Kettle warranty")


def test_replacing_a_document_drops_the_old_text_without_duplicates():
    service, _ = build()
    service.add_documents([KETTLE])
    result = service.add_documents(
        [NewDocument(id="kettle", text="Toasters are covered for five years")]
    )
    assert result["replaced"] == 1 and result["added"] == 0
    for mode in ("bm25", "dense", "hybrid"):
        hits = ids_of(service, "kettle warranty toasters", mode)
        assert hits.count("kettle") == 1, (mode, hits)
    assert ids_of(service, "kettle", "bm25") == []
    assert ids_of(service, "toasters five years", "bm25")[0] == "kettle"
    assert service.snapshot()["documents"] == 4


def test_deleted_document_is_gone_from_every_mode():
    service, _ = build()
    service.add_documents([KETTLE])
    assert service.delete_document("kettle") == 1
    for mode in ALL_MODES:
        assert "kettle" not in ids_of(service, "kettle warranty", mode), mode
    assert service.get_document("kettle") is None
    assert service.delete_document("kettle") == 0
    assert service.delete_document("d1") == 1
    assert "d1" not in ids_of(service, "aspirin heart attack", "dense")
    assert service.snapshot()["documents"] == 2


def test_long_document_is_chunked_and_deleted_as_one():
    service, _ = build()
    words = " ".join(f"word{i}" for i in range(30))
    result = service.add_documents([NewDocument(id="manual", text=words)])
    assert result["passages"] == 3
    passages = [p["id"] for p in service.get_document("manual")["passages"]]
    assert passages == ["manual#0", "manual#1", "manual#2"]
    assert ids_of(service, "word25", "bm25") == ["manual#2"]
    assert service.delete_document("manual") == 3
    assert ids_of(service, "word25", "bm25") == []


def test_answer_can_quote_an_added_document():
    service, _ = build()
    service.add_documents([KETTLE])
    answer = service.answer("how long is the kettle warranty", mode="hybrid", k=5)
    assert any(e["doc_id"] == "kettle" for e in answer["evidence"]), answer
    assert "two year warranty" in answer["answer"].lower(), answer


def test_dense_index_is_compacted_after_many_replacements():
    service, _ = build()
    live = service.live
    for n in range(300):
        service.add_documents([NewDocument(id="kettle", text=f"kettle version {n} warranty")])
    assert len(live.dense.dead) < 300
    assert len(live.dense.corpus_ids) == len(live.dense.index.vectors)
    hits = ids_of(service, "kettle version 299 warranty", "dense", k=4)
    assert hits[0] == "kettle" and hits.count("kettle") == 1


@pytest.mark.parametrize(
    "docs, message",
    [
        ([NewDocument(id="a#1", text="x")], "must not contain '#'"),
        ([NewDocument(id="a", text="x"), NewDocument(id="a", text="y")], "appears twice"),
        ([NewDocument(id="a", text="   ")], "has no text"),
        ([NewDocument(id=" a", text="x")], "spaces at the ends"),
    ],
)
def test_bad_documents_are_refused_whole(docs, message):
    from neuralsearch.api.store import DocumentError

    service, _ = build()
    with pytest.raises(DocumentError, match=message):
        service.add_documents(docs)
    assert service.snapshot()["documents"] == 3


# --------------------------------------------------------------- persistence
def test_changes_survive_a_restart_without_re_encoding(tmp_path):
    service, _ = build(tmp_path)
    service.add_documents([KETTLE, NewDocument(id="toaster", text="Toasters have no warranty")])
    service.delete_document("d2")
    service.add_documents([NewDocument(id="toaster", text="Toasters now have a one year warranty")])

    restarted, encoder = build(tmp_path)
    calls_before = encoder.calls
    report = restarted.live.replay()
    assert report == {"operations": 3, "vector_batches_reused": 2}
    assert encoder.calls == calls_before
    assert set(restarted.texts) == {"d1", "d3", "kettle", "toaster"}
    assert ids_of(restarted, "one year warranty toasters", "dense")[0] == "toaster"
    assert ids_of(restarted, "kettle", "bm25") == ["kettle"]


def test_a_different_encoder_re_encodes_on_replay(tmp_path):
    service, _ = build(tmp_path)
    service.add_documents([KETTLE])
    restarted, encoder = build(tmp_path, name="another-model")
    calls_before = encoder.calls
    assert restarted.live.replay()["vector_batches_reused"] == 0
    assert encoder.calls == calls_before + 1
    assert ids_of(restarted, "kettle warranty", "dense")[0] == "kettle"


def test_a_damaged_last_line_is_skipped(tmp_path):
    service, _ = build(tmp_path)
    service.add_documents([KETTLE])
    log = tmp_path / "store" / "log.jsonl"
    with log.open("a", encoding="utf-8") as handle:
        handle.write('{"op": "add", "documents": [{"id": "half')
    restarted, _ = build(tmp_path)
    assert restarted.live.replay()["operations"] == 1
    assert "kettle" in restarted.texts


def test_log_holds_data_only(tmp_path):
    service, _ = build(tmp_path)
    service.add_documents([KETTLE])
    lines = (tmp_path / "store" / "log.jsonl").read_text().splitlines()
    op = json.loads(lines[0])
    assert op["op"] == "add" and op["encoder"] == "hash-64" and op["passages"] == ["kettle"]
    [vectors] = (tmp_path / "store" / "vectors").glob("*.npy")
    assert np.load(vectors, allow_pickle=False).shape == (1, DIM)


# ------------------------------------------------------------- vector index
@pytest.mark.parametrize(
    "kind",
    [
        k
        for k in ("flat", "own-hnsw", "hnswlib", "faiss-flat", "faiss-hnsw")
        if k in available_index_kinds()
    ],
)
def test_vector_indexes_grow_in_place(kind):
    rng = np.random.default_rng(0)
    base = rng.normal(size=(50, 16)).astype(np.float32)
    extra = rng.normal(size=(5, 16)).astype(np.float32)
    index = make_index(kind, dim=16)
    index.build(base)
    index.add(extra)
    assert index.vectors.shape == (55, 16)
    for offset, vector in enumerate(extra):
        ids, _ = index.search(vector, k=1)
        assert ids[0] == 50 + offset


def test_dense_retriever_skips_removed_vectors():
    encoder = HashEncoder()
    texts = list(BASE.values())
    dense = DenseRetriever(encoder, list(BASE), encoder.encode_passages(texts), "flat")
    assert dense.remove(["d1"]) == 1
    assert "d1" not in [d for d, _ in dense.search("aspirin heart attack", k=3)]
    assert len(dense.search("aspirin", k=3)) == 2
    assert dense.compact() == 1
    assert dense.corpus_ids == ["d2", "d3"] and dense.dead == set()


def test_writer_waits_for_readers():
    lock = RWLock()
    order: list[str] = []
    reading = threading.Event()

    def reader():
        with lock.read():
            reading.set()
            time.sleep(0.1)
            order.append("read done")

    def writer():
        reading.wait()
        with lock.write():
            order.append("write")

    threads = [threading.Thread(target=reader), threading.Thread(target=writer)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(2)
    assert order == ["read done", "write"]


# -------------------------------------------------------------------- HTTP
def client_for(**settings):
    service, _ = build()
    return TestClient(
        create_app(service=service, bootstrap=False, security=SecuritySettings(**settings))
    )


DOC = {"documents": [{"id": "kettle", "text": "Every kettle has a two year warranty"}]}


def test_http_writes_are_refused_without_any_key():
    client = client_for()
    response = client.post("/documents", json=DOC)
    assert response.status_code == 403
    assert "NEURALSEARCH_ADMIN_KEYS" in response.json()["detail"]
    assert client.delete("/documents/d1").status_code == 403


def test_http_open_writes_for_local_use():
    client = client_for(open_writes=True)
    assert client.post("/documents", json=DOC).json()["documents"] == 4
    hits = client.post("/search", json={"query": "kettle", "mode": "bm25", "k": 1}).json()
    assert hits["results"][0]["doc_id"] == "kettle"
    assert client.get("/documents/kettle").json()["id"] == "kettle"
    assert client.delete("/documents/kettle").json() == {"deleted": "kettle", "passages": 1}
    assert client.delete("/documents/kettle").status_code == 404
    assert client.get("/documents/kettle").status_code == 404


def test_http_any_api_key_writes_when_no_admin_keys():
    client = client_for(api_keys=frozenset({"reader"}))
    assert client.post("/documents", json=DOC).status_code == 401
    assert client.post("/documents", json=DOC, headers={"X-API-Key": "reader"}).status_code == 200


def test_http_admin_keys_separate_readers_from_writers():
    client = client_for(api_keys=frozenset({"reader"}), admin_keys=frozenset({"admin"}))
    reader = {"X-API-Key": "reader"}
    admin = {"Authorization": "Bearer admin"}
    refused = client.post("/documents", json=DOC, headers=reader)
    assert refused.status_code == 403 and "may not change" in refused.json()["detail"]
    assert client.post("/documents", json=DOC, headers=admin).status_code == 200
    assert client.get("/documents/kettle", headers=reader).status_code == 200
    assert client.post("/search", json={"query": "kettle"}, headers=admin).status_code == 200
    assert client.delete("/documents/kettle", headers=reader).status_code == 403
    assert client.delete("/documents/kettle", headers=admin).status_code == 200


def test_http_validation():
    client = client_for(open_writes=True)
    bad_id = {"documents": [{"id": "a#1", "text": "x"}]}
    assert client.post("/documents", json=bad_id).status_code == 400
    assert client.post("/documents", json={"documents": []}).status_code == 422
    too_many = {"documents": [{"id": f"d{n}x", "text": "x"} for n in range(257)]}
    assert client.post("/documents", json=too_many).status_code == 422
    nested = {"documents": [{"id": "a", "text": "x", "metadata": {"k": {"deep": 1}}}]}
    assert client.post("/documents", json=nested).status_code == 422


def test_http_ids_with_slashes():
    client = client_for(open_writes=True)
    doc = {"documents": [{"id": "policies/refunds.md", "text": "Refunds take 14 days"}]}
    assert client.post("/documents", json=doc).status_code == 200
    assert client.get("/documents/policies/refunds.md").status_code == 200
    assert client.delete("/documents/policies/refunds.md").status_code == 200


# ------------------------------------------------------------- BM25 in place
def test_bm25_changes_in_place_and_matches_a_rebuild(caplog):
    service, _ = build()
    bm25 = service.retrievers["bm25"]
    bm25 = getattr(bm25, "_inner", bm25)
    index = bm25.index

    service.add_documents([KETTLE])
    service.add_documents([NewDocument(id="kettle", text="Toasters are covered for five years")])
    service.add_documents(
        [NewDocument(id="manual", text=" ".join(f"word{i} kettle" for i in range(30)))]
    )
    service.delete_document("d2")
    assert bm25.index is index, "a change rebuilt BM25 instead of updating it"

    live = service.live
    ids = [pid for pid in live.corpus_ids if pid in live.texts]
    fresh = BM25Retriever(ids, [live.texts[pid] for pid in ids]).index
    for query in ("kettle", "toasters five years", "heart attack", "word3", "insulin"):
        assert bm25.search(query, k=20) == fresh.search(query, top_k=20)
    assert not [r for r in caplog.records if "rebuilt in full" in r.getMessage()]


def test_bm25_falls_back_to_a_rebuild_when_texts_drift(caplog):
    service, _ = build()
    bm25 = service.retrievers["bm25"]
    bm25 = getattr(bm25, "_inner", bm25)
    index = bm25.index
    # Change a base text behind the index's back: the removal no longer matches.
    service.live.texts["d1"] = "something else entirely"
    service.delete_document("d1")
    assert bm25.index is not index
    assert "d1" not in bm25.index
    assert ids_of(service, "aspirin", "bm25") == []
    assert any("rebuilt in full" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------ graph in place
def _graph_edges(graph_obj):
    return {
        tuple(sorted((str(u), str(v)))): float(data["weight"])
        for u, v, data in graph_obj.graph.edges(data=True)
    }


def test_live_graph_matches_cold_rebuild_across_add_replace_delete_and_replay(tmp_path):
    service, _ = build(tmp_path)
    service.add_documents(
        [
            KETTLE,
            NewDocument(
                id="heart_note",
                text="Aspirin and Statins help patients with heart disease and cholesterol.",
            ),
        ]
    )
    # Replace a single-passage doc with a multi-chunk doc, then shrink it back.
    long_heart = " ".join(f"Aspirin cholesterol term{i}" for i in range(28))
    service.add_documents([NewDocument(id="heart_note", text=long_heart)])
    service.add_documents(
        [NewDocument(id="heart_note", text="Statins lower cholesterol in heart disease patients.")]
    )
    service.delete_document("d2")

    live = service.live
    assert live.graph is not None
    expected_texts = {pid: live.texts[pid] for pid in live.corpus_ids if pid in live.texts}
    fresh = build_graph(expected_texts, extractor=EntityExtractor(backend="regex"), progress=False)

    assert set(live.graph.graph.nodes) == set(fresh.graph.nodes)
    assert _graph_edges(live.graph) == pytest.approx(_graph_edges(fresh))
    assert live.graph.entity_doc_freq == fresh.entity_doc_freq
    assert live.graph.dropped_entities == fresh.dropped_entities
    assert live.graph.passage_entities == fresh.passage_entities

    # Graph rankings after replay must match the running service and a cold build.
    restarted, _ = build(tmp_path)
    restarted.live.replay()
    assert restarted.live.graph is not None
    assert set(restarted.live.graph.graph.nodes) == set(fresh.graph.nodes)
    assert _graph_edges(restarted.live.graph) == pytest.approx(_graph_edges(fresh))
    for query in ("heart disease", "kettle warranty", "insulin diabetes"):
        assert ids_of(service, query, "graph") == ids_of(restarted, query, "graph")
        fresh_graph_ret = GraphRetriever(fresh, restarted.retrievers["hybrid"]._inner, hops=2)
        assert ids_of(restarted, query, "graph") == [
            doc_id for doc_id, _ in fresh_graph_ret.search(query, k=10)
        ]


def test_live_add_replaces_batch_in_one_graph_rebuild(monkeypatch):
    import neuralsearch.graph.build as graph_build

    service, _ = build()
    rebuilds = 0
    original = graph_build._rebuild_in_place

    def counted(graph_obj):
        nonlocal rebuilds
        rebuilds += 1
        return original(graph_obj)

    monkeypatch.setattr(graph_build, "_rebuild_in_place", counted)
    service.add_documents(
        [
            NewDocument(id="d1", text="Aspirin updated for heart attack prevention."),
            NewDocument(id="d2", text="Statins updated for cholesterol control."),
        ]
    )
    assert rebuilds == 1
