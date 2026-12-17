"""BEIR dataset loader with download, checksum verification and a local cache.

The datasets are published as zip archives at
``https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets``. We keep
the download, the sha256 check and the parsing here so that every benchmark
script reads the corpus through one code path.

A BEIR archive contains:

```
<name>/
  corpus.jsonl   {"_id": ..., "title": ..., "text": ...}
  queries.jsonl  {"_id": ..., "text": ...}
  qrels/
    test.tsv     query-id \t corpus-id \t score
```
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from neuralsearch.config import DATA_DIR

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"

# sha256 of the published archives (recorded by CI on 2026-12-16). A download
# that does not match is deleted. Datasets not listed are printed, not checked.
KNOWN_SHA256: dict[str, str] = {
    "scifact": "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    "fiqa": "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02",
    "nfcorpus": "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
    "arguana": "cfdf79adce27a401b3cd3ea267903134dbfab2c6afeb95d7fe5724a00bf7557b",
}

# Datasets whose queries are questions rather than keyword strings do better
# with different fusion weights; this is only a hint, never a hard rule.
QUESTION_DATASETS = {"scifact", "fiqa", "hotpotqa", "msmarco", "nfcorpus", "trec-covid"}


@dataclass
class BEIRDataset:
    """A loaded BEIR split with the split name kept for provenance."""

    name: str
    corpus: dict[str, dict[str, str]]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    split: str = "test"
    root: Path | None = None
    meta: dict[str, str] = field(default_factory=dict)
    # Reference answers by query id, where the set has them (multi-hop sets).
    answers: dict[str, list[str]] = field(default_factory=dict)

    @property
    def corpus_ids(self) -> list[str]:
        return list(self.corpus)

    @property
    def query_ids(self) -> list[str]:
        return list(self.queries)

    def text(self, doc_id: str) -> str:
        """Full document text with the title prepended (BEIR convention)."""
        doc = self.corpus[doc_id]
        title = (doc.get("title") or "").strip()
        body = (doc.get("text") or "").strip()
        return f"{title} {body}".strip() if title else body

    def corpus_texts(self) -> tuple[list[str], list[str]]:
        ids = self.corpus_ids
        return ids, [self.text(doc_id) for doc_id in ids]

    def filtered_qrels(self) -> dict[str, dict[str, int]]:
        """Keep only qrels rows whose document is in the corpus."""
        out: dict[str, dict[str, int]] = {}
        for qid, rows in self.qrels.items():
            kept = {did: rel for did, rel in rows.items() if did in self.corpus}
            if kept:
                out[qid] = kept
        return out

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "split": self.split,
            "documents": len(self.corpus),
            "queries": len(self.queries),
            "graded_qrels": any(rel > 1 for rows in self.qrels.values() for rel in rows.values()),
            "judged_pairs": sum(len(rows) for rows in self.qrels.values()),
        }


def _complete(folder: Path) -> bool:
    """True when a dataset folder holds all three required parts.

    An interrupted extraction can leave ``corpus.jsonl`` behind without the
    qrels; checking every part stops us from trusting a half-written cache.
    """
    return (
        (folder / "corpus.jsonl").exists()
        and (folder / "queries.jsonl").exists()
        and any((folder / "qrels").glob("*.tsv"))
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_resumable(url: str, archive: Path, attempts: int = 6) -> None:
    """Download with HTTP Range resume and retries.

    The BEIR host is slow and drops long reads, so a partial ``.zip.part`` is
    kept and continued rather than restarted. Each attempt only waits as long as
    the transfer keeps making progress.
    """
    import requests

    tmp = archive.with_suffix(archive.suffix + ".part")
    for attempt in range(1, attempts + 1):
        offset = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with requests.get(url, stream=True, timeout=(30, 300), headers=headers) as response:
                if response.status_code == 416:  # already complete
                    break
                response.raise_for_status()
                mode = "ab" if offset and response.status_code == 206 else "wb"
                with tmp.open(mode) as handle:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        handle.write(chunk)
                break
        except (requests.RequestException, ConnectionError) as exc:
            size = tmp.stat().st_size if tmp.exists() else 0
            print(f"[data] download attempt {attempt} failed at {size} bytes: {exc}")
            if attempt == attempts:
                raise
    tmp.replace(archive)


def download_beir(name: str, data_dir: Path | None = None, force: bool = False) -> Path:
    """Download and extract a BEIR dataset, returning its folder.

    The archive is cached in ``<data_dir>/beir/<name>.zip`` and the extracted
    folder in ``<data_dir>/beir/<name>``. Nothing is fetched twice.
    """

    root = Path(data_dir or DATA_DIR) / "beir"
    root.mkdir(parents=True, exist_ok=True)
    folder = root / name
    if folder.exists() and not force and _complete(folder):
        return folder

    archive = root / f"{name}.zip"
    if force or not archive.exists():
        url = f"{BEIR_BASE_URL}/{name}.zip"
        _download_resumable(url, archive)

    digest = _sha256(archive)
    pinned = KNOWN_SHA256.get(name, "")
    if pinned and digest != pinned:
        archive.unlink(missing_ok=True)
        raise ValueError(
            f"checksum mismatch for {name}: expected {pinned}, got {digest}. "
            "The archive was deleted; re-run to download again."
        )
    print(f"[data] {name} archive sha256={digest}")

    if folder.exists():
        shutil.rmtree(folder)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(root)
    # Some archives nest an extra directory level.
    if not (folder / "corpus.jsonl").exists():
        candidates = [p for p in root.iterdir() if p.is_dir() and (p / "corpus.jsonl").exists()]
        if len(candidates) == 1:
            candidates[0].rename(folder)
    return folder


def _read_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_corpus(path: Path) -> dict[str, dict[str, str]]:
    corpus: dict[str, dict[str, str]] = {}
    for row in _read_jsonl(path):
        corpus[str(row["_id"])] = {
            "title": row.get("title") or "",
            "text": row.get("text") or "",
        }
    return corpus


def load_queries(path: Path) -> dict[str, str]:
    return {str(row["_id"]): row["text"] for row in _read_jsonl(path)}


def load_answers(path: Path) -> dict[str, list[str]]:
    """Reference answers kept in ``metadata.answers`` (our multi-hop sets)."""
    answers: dict[str, list[str]] = {}
    for row in _read_jsonl(path):
        found = (row.get("metadata") or {}).get("answers")
        if found:
            answers[str(row["_id"])] = [str(a) for a in found]
    return answers


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open("r", encoding="utf-8") as handle:
        header = handle.readline()
        if not header.lower().startswith(("query", "qid", "topic")):
            handle.seek(0)  # header-less TREC file
            header = ""
        for line in handle:
            # Tab-separated ids can contain spaces (paragraph titles in
            # HotpotQA), so only fall back to whitespace splitting without tabs.
            parts = line.rstrip("\n").split("\t") if "\t" in line else line.split()
            if len(parts) < 3:
                continue
            qid, did, rel = parts[0], parts[1], parts[2]
            qrels.setdefault(qid, {})[did] = int(float(rel))
    return qrels


def load_beir(
    name: str,
    split: str = "test",
    data_dir: Path | None = None,
    download: bool = True,
) -> BEIRDataset:
    """Load a BEIR dataset by name, downloading it on first use."""
    root = Path(data_dir or DATA_DIR) / "beir" / name
    if download and not _complete(root):
        root = download_beir(name, data_dir=data_dir)
    if not _complete(root):
        raise FileNotFoundError(f"{root} does not contain a BEIR dataset (corpus.jsonl)")

    corpus = load_corpus(root / "corpus.jsonl")
    queries_path = root / "queries.jsonl"
    queries = load_queries(queries_path) if queries_path.exists() else {}
    answers = load_answers(queries_path) if queries_path.exists() else {}
    qrels_dir = root / "qrels"
    qrels_path = qrels_dir / f"{split}.tsv"
    if not qrels_path.exists():
        found = sorted(qrels_dir.glob("*.tsv"))
        if not found:
            raise FileNotFoundError(f"no qrels file in {qrels_dir}")
        qrels_path = found[0]
        split = qrels_path.stem
    qrels = load_qrels(qrels_path)
    return BEIRDataset(
        name=name,
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        split=split,
        root=root,
        meta={"qrels_file": str(qrels_path.name)},
        answers=answers,
    )
