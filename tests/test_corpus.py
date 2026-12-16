"""Customer corpus loading: formats, chunking, fingerprints and errors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neuralsearch.data.corpus import (
    CorpusError,
    chunk_words,
    fingerprint,
    load_documents,
)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _minimal_pdf(text: str) -> bytes:
    """A one-page PDF with ``text`` in Helvetica, built by hand (no writer library)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)


# ------------------------------------------------------------------- formats
def test_jsonl_with_ids_titles_and_alternate_text_field(tmp_path):
    path = _write_jsonl(
        tmp_path / "docs.jsonl",
        [
            {"id": "a", "title": "Returns", "text": "Items can be returned within 30 days."},
            {"doc_id": "b", "content": "Shipping takes three to five days."},
            {"body": "No id here, so the row number is used."},
        ],
    )
    dataset = load_documents(path)
    assert list(dataset.corpus) == ["a", "b", "docs-3"]
    assert dataset.text("a") == "Returns Items can be returned within 30 days."
    assert dataset.queries == {} and dataset.qrels == {}
    assert dataset.meta["documents"] == "3"
    assert dataset.name.startswith("docs-")


def test_csv_with_header_case_and_whitespace(tmp_path):
    path = tmp_path / "faq.csv"
    path.write_text(" ID ,Title,TEXT\n1,Hours,Open nine to five.\n2,,Closed on Sundays.\n")
    dataset = load_documents(path)
    assert dataset.corpus["1"] == {"title": "Hours", "text": "Open nine to five."}
    assert dataset.corpus["2"]["title"] == ""


def test_folder_reads_text_markdown_and_nested_files(tmp_path):
    (tmp_path / "policies").mkdir()
    (tmp_path / "policies" / "refunds.md").write_text("# Refunds\nMoney back in 14 days.")
    (tmp_path / "about.txt").write_text("We sell tea.")
    (tmp_path / "empty.txt").write_text("   ")
    (tmp_path / ".hidden.txt").write_text("should be skipped")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    dataset = load_documents(tmp_path, name="Shop Docs")
    assert sorted(dataset.corpus) == ["about.txt", "policies/refunds.md"]
    assert dataset.corpus["about.txt"]["title"] == "about"
    assert dataset.name.startswith("shop-docs-")


def test_pdf_text_is_extracted(tmp_path):
    pytest.importorskip("pypdf")
    (tmp_path / "manual.pdf").write_bytes(_minimal_pdf("Warranty lasts two years"))
    dataset = load_documents(tmp_path)
    assert "Warranty lasts two years" in dataset.corpus["manual.pdf"]["text"]


def test_pdf_without_pypdf_explains_the_fix(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "pypdf":
            raise ImportError("no pypdf")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    (tmp_path / "manual.pdf").write_bytes(b"%PDF-1.4")
    with pytest.raises(CorpusError, match=r"neuralsearch\[ingest\]"):
        load_documents(tmp_path)


# ------------------------------------------------------------------ chunking
def test_chunking_splits_long_documents_with_overlap(tmp_path):
    words = [f"w{i}" for i in range(25)]
    chunks = chunk_words(" ".join(words), max_words=10, overlap=3)
    assert chunks[0].split() == words[0:10]
    assert chunks[1].split()[:3] == words[7:10]
    assert chunks[-1].split()[-1] == "w24"
    assert all(len(chunk.split()) <= 10 for chunk in chunks)

    (tmp_path / "long.txt").write_text(" ".join(words))
    dataset = load_documents(tmp_path, max_words=10, overlap=3)
    assert list(dataset.corpus)[:2] == ["long.txt#0", "long.txt#1"]
    assert dataset.meta["documents"] == "1"
    assert int(dataset.meta["passages"]) == len(chunks)


def test_short_documents_keep_their_id():
    assert chunk_words("one two three", max_words=10, overlap=2) == ["one two three"]
    assert chunk_words("   ", max_words=10, overlap=2) == []


@pytest.mark.parametrize(("max_words", "overlap"), [(0, 0), (5, 5), (5, -1)])
def test_chunking_rejects_bad_settings(max_words, overlap):
    with pytest.raises(ValueError):
        chunk_words("a b c", max_words=max_words, overlap=overlap)


# --------------------------------------------------------------- fingerprint
def test_fingerprint_changes_with_content_and_names_the_cache(tmp_path):
    path = _write_jsonl(tmp_path / "docs.jsonl", [{"id": "a", "text": "first version"}])
    before = load_documents(path)
    again = load_documents(path)
    assert before.name == again.name
    _write_jsonl(path, [{"id": "a", "text": "second version"}])
    after = load_documents(path)
    assert after.name != before.name
    assert fingerprint(after.corpus) == after.meta["fingerprint"]


# -------------------------------------------------------------------- errors
def test_errors_are_specific(tmp_path):
    with pytest.raises(CorpusError, match="does not exist"):
        load_documents(tmp_path / "missing")

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "a", "text": "ok"}\nnot json\n')
    with pytest.raises(CorpusError, match="line 2 is not valid JSON"):
        load_documents(bad)

    no_text = _write_jsonl(tmp_path / "no_text.jsonl", [{"id": "a", "title": "only"}])
    with pytest.raises(CorpusError, match="row 1 has no text field"):
        load_documents(no_text)

    dupes = _write_jsonl(
        tmp_path / "dupes.jsonl", [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}]
    )
    with pytest.raises(CorpusError, match="duplicate document id 'a'"):
        load_documents(dupes)

    csv_without_text = tmp_path / "t.csv"
    csv_without_text.write_text("id,title\n1,x\n")
    with pytest.raises(CorpusError, match="no text column"):
        load_documents(csv_without_text)

    (tmp_path / "notes.docx").write_bytes(b"PK")
    with pytest.raises(CorpusError, match="unsupported file type"):
        load_documents(tmp_path / "notes.docx")

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(CorpusError, match="no documents with text"):
        load_documents(empty)


# ----------------------------------------------------------- serving path
def test_runner_serves_bm25_over_a_customer_corpus(tmp_path):
    from neuralsearch.bench.pipeline import BenchmarkRunner

    path = _write_jsonl(
        tmp_path / "docs.jsonl",
        [
            {"id": "refund", "text": "Refunds are paid back to the original card within 14 days."},
            {"id": "ship", "text": "Orders ship from Kathmandu within two working days."},
        ],
    )
    runner = BenchmarkRunner(load_documents(path), out_dir=tmp_path / "results")
    assert runner.query_ids == []
    hits = runner.bm25().search("when do refunds arrive", k=1)
    assert hits[0][0] == "refund"


def test_bootstrap_prefers_the_customer_corpus(tmp_path, monkeypatch):
    from neuralsearch.api.bootstrap import resolve_corpus

    path = _write_jsonl(tmp_path / "docs.jsonl", [{"id": "a", "text": "hello world"}])
    monkeypatch.setenv("NEURALSEARCH_DATASET", "nfcorpus")
    monkeypatch.delenv("NEURALSEARCH_CORPUS", raising=False)
    assert resolve_corpus() == "nfcorpus"
    assert resolve_corpus("scifact") == "scifact"

    monkeypatch.setenv("NEURALSEARCH_CORPUS", str(path))
    monkeypatch.setenv("NEURALSEARCH_CORPUS_NAME", "help-centre")
    dataset = resolve_corpus()
    assert dataset.name.startswith("help-centre-")
    assert list(dataset.corpus) == ["a"]
