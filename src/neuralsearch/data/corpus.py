"""Load a customer's own documents as a searchable corpus.

The benchmark path reads BEIR datasets, which come with queries and relevance
labels. A real deployment has neither: it has a folder of files or an export
from another system. ``load_documents`` turns any of these into the same
``BEIRDataset`` shape the rest of the stack already understands, with empty
queries and qrels:

* a ``.jsonl`` file, one document per line;
* a ``.csv`` file with a header row;
* a ``.txt``, ``.md`` or ``.pdf`` file;
* a folder, searched recursively for all of the above.

JSONL and CSV rows need a text field (``text``, ``content`` or ``body``) and may
carry an id (``id``, ``_id`` or ``doc_id``) and a ``title``. Rows without an id
are numbered by position. Long documents are split into overlapping passages so
every passage fits the encoder's window; a passage of document ``d`` gets the id
``d#n``.

The corpus name includes a fingerprint of every id and text, so caches built
from it (embeddings, graph) can never be reused for different content.

PDF text needs the optional ``pypdf`` package (``pip install "neuralsearch[ingest]"``).
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from neuralsearch.data.beir import BEIRDataset

TEXT_FIELDS = ("text", "content", "body")
ID_FIELDS = ("id", "_id", "doc_id")
FILE_SUFFIXES = (".txt", ".md", ".pdf")
TABLE_SUFFIXES = (".jsonl", ".csv")

DEFAULT_CHUNK_WORDS = 300
DEFAULT_OVERLAP_WORDS = 50


class CorpusError(ValueError):
    """The input cannot be turned into a corpus; the message says why."""


@dataclass(frozen=True)
class RawDocument:
    """One document before chunking."""

    doc_id: str
    title: str
    text: str
    source: str


# --------------------------------------------------------------------- readers
def _first(row: dict[str, object], fields: Iterable[str]) -> str:
    for name in fields:
        value = row.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _rows_to_documents(rows: Iterable[dict[str, object]], source: Path) -> Iterator[RawDocument]:
    for position, row in enumerate(rows, start=1):
        text = _first(row, TEXT_FIELDS)
        if not text:
            raise CorpusError(
                f"{source}: row {position} has no text field "
                f"(expected one of {', '.join(TEXT_FIELDS)})"
            )
        doc_id = _first(row, ID_FIELDS) or f"{source.stem}-{position}"
        title = str(row.get("title") or "").strip()
        yield RawDocument(doc_id=doc_id, title=title, text=text, source=str(source))


def _read_jsonl(path: Path) -> Iterator[RawDocument]:
    def rows() -> Iterator[dict[str, object]]:
        with path.open("r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise CorpusError(f"{path}: line {number} is not valid JSON ({exc})") from exc
                if not isinstance(row, dict):
                    raise CorpusError(f"{path}: line {number} is not a JSON object")
                yield row

    yield from _rows_to_documents(rows(), path)


def _read_csv(path: Path) -> Iterator[RawDocument]:
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise CorpusError(f"{path}: the CSV has no header row")
        columns = {name.strip().lower() for name in reader.fieldnames if name}
        if not columns.intersection(TEXT_FIELDS):
            raise CorpusError(f"{path}: no text column (expected one of {', '.join(TEXT_FIELDS)})")
        rows = (
            {(key or "").strip().lower(): value for key, value in row.items()} for row in reader
        )
        yield from _rows_to_documents(rows, path)


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise CorpusError(
            f'{path}: reading PDF needs pypdf; install it with `pip install "neuralsearch[ingest]"`'
        ) from exc
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _read_file(path: Path, root: Path) -> Iterator[RawDocument]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        yield from _read_jsonl(path)
        return
    if suffix == ".csv":
        yield from _read_csv(path)
        return
    text = (
        _read_pdf(path) if suffix == ".pdf" else path.read_text(encoding="utf-8", errors="replace")
    )
    text = text.strip()
    if not text:
        return  # empty files and image-only PDFs carry nothing to search
    relative = path.relative_to(root).as_posix() if path != root else path.name
    yield RawDocument(doc_id=relative, title=path.stem, text=text, source=str(path))


def iter_raw_documents(path: Path) -> Iterator[RawDocument]:
    """Yield every document under ``path`` (a supported file or a folder)."""
    path = Path(path).expanduser()
    if not path.exists():
        raise CorpusError(f"{path} does not exist")
    if path.is_file():
        if path.suffix.lower() not in FILE_SUFFIXES + TABLE_SUFFIXES:
            raise CorpusError(
                f"{path}: unsupported file type; use one of "
                f"{', '.join(FILE_SUFFIXES + TABLE_SUFFIXES)}"
            )
        yield from _read_file(path, path)
        return
    for file in sorted(path.rglob("*")):
        if not file.is_file() or any(part.startswith(".") for part in file.relative_to(path).parts):
            continue
        if file.suffix.lower() in FILE_SUFFIXES + TABLE_SUFFIXES:
            yield from _read_file(file, path)


# -------------------------------------------------------------------- chunking
def chunk_words(
    text: str,
    max_words: int = DEFAULT_CHUNK_WORDS,
    overlap: int = DEFAULT_OVERLAP_WORDS,
) -> list[str]:
    """Split ``text`` into passages of at most ``max_words`` words.

    Consecutive passages share ``overlap`` words so a sentence cut at a
    boundary still appears whole in one of them.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if not 0 <= overlap < max_words:
        raise ValueError("overlap must be in [0, max_words)")
    words = text.split()
    if len(words) <= max_words:
        return [" ".join(words)] if words else []
    step = max_words - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks


# --------------------------------------------------------------------- loading
def fingerprint(corpus: dict[str, dict[str, str]]) -> str:
    """Stable digest of every id, title and text, in corpus order."""
    digest = hashlib.sha256()
    for doc_id, doc in corpus.items():
        for part in (doc_id, doc.get("title", ""), doc.get("text", "")):
            digest.update(part.encode("utf-8"))
            digest.update(b"\x00")
    return digest.hexdigest()


def load_documents(
    path: str | Path,
    name: str | None = None,
    max_words: int = DEFAULT_CHUNK_WORDS,
    overlap: int = DEFAULT_OVERLAP_WORDS,
) -> BEIRDataset:
    """Read ``path`` into a corpus with no queries or relevance labels.

    ``name`` labels the corpus (default: the file or folder name); the returned
    dataset's ``name`` adds a content fingerprint so caches stay correct.
    """
    source = Path(path).expanduser()
    corpus: dict[str, dict[str, str]] = {}
    sources: dict[str, str] = {}
    documents = 0
    for document in iter_raw_documents(source):
        documents += 1
        pieces = chunk_words(document.text, max_words=max_words, overlap=overlap)
        for number, piece in enumerate(pieces):
            doc_id = document.doc_id if len(pieces) == 1 else f"{document.doc_id}#{number}"
            if doc_id in corpus:
                raise CorpusError(
                    f"duplicate document id {doc_id!r} (in {sources[doc_id]} and {document.source})"
                )
            corpus[doc_id] = {"title": document.title, "text": piece}
            sources[doc_id] = document.source
            if document.source != str(source):
                # Folder corpora: the file, relative to the folder, so a client
                # can filter on it ("source": "policies/refunds.md").
                corpus[doc_id]["source"] = _relative(document.source, source)
    if not corpus:
        raise CorpusError(f"{source}: no documents with text were found")

    label = _slug(name or source.stem or "corpus")
    digest = fingerprint(corpus)
    return BEIRDataset(
        name=f"{label}-{digest[:12]}",
        corpus=corpus,
        queries={},
        qrels={},
        split="none",
        root=source,
        meta={
            "source": str(source),
            "fingerprint": digest,
            "documents": str(documents),
            "passages": str(len(corpus)),
        },
    )


def _relative(path: str, root: Path) -> str:
    try:
        return Path(path).relative_to(root).as_posix()
    except ValueError:
        return Path(path).name


def _slug(value: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_" else "-" for c in value.lower())
    return cleaned.strip("-") or "corpus"


def main(argv: list[str] | None = None) -> int:
    """``python -m neuralsearch.data.corpus PATH``: check a corpus before serving it."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("path")
    parser.add_argument("--max-words", type=int, default=DEFAULT_CHUNK_WORDS)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP_WORDS)
    args = parser.parse_args(argv)
    try:
        dataset = load_documents(args.path, max_words=args.max_words, overlap=args.overlap)
    except CorpusError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"name": dataset.name, **dataset.meta}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
