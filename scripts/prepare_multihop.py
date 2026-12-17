"""Build BEIR-format multi-hop sets.

Two kinds of set are built here.

The **1k sets** follow the HippoRAG 2 protocol (Gutierrez et al., 2025): 1,000
dev questions each from HotpotQA, 2WikiMultiHopQA and MuSiQue, retrieved over
one corpus pooled from all the candidate paragraphs of those questions. They
come from the ``osunlp/HippoRAG_2`` dataset on the Hugging Face Hub, so our
Recall@2 and Recall@5 can be read next to the numbers published for HippoRAG,
HippoRAG 2, RAPTOR, LightRAG and GraphRAG on the same questions and corpus.

    python scripts/prepare_multihop.py --sets hotpotqa,2wikimultihopqa,musique

writes ``data/beir/hotpotqa-1k``, ``2wiki-1k`` and ``musique-1k``. Each folder
gets a ``SOURCE.json`` with the Hub revision and the sha256 of every file read,
and the gold answers go into ``queries.jsonl`` under ``metadata.answers`` for the
answer metrics. ``--probe`` prints the first record of each file and stops.

The older **mini sets** are kept for the results already in the README:

Each question ships with its distractor paragraphs. We keep only those
paragraphs, so the corpus stays small enough to build a graph in minutes while
the questions keep their real multi-hop structure: the answer needs facts from
two or more paragraphs that share few query terms.

Writes ``data/beir/<name>/`` in BEIR layout, so ``load_beir`` reads it with no
extra code. Gold supporting paragraphs become qrels rows.

    python scripts/prepare_multihop.py --hotpot 300 --musique 200 --sets ""
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "beir"

HIPPORAG_REPO = "osunlp/HippoRAG_2"
# File stem on the Hub -> folder name under data/beir.
HIPPORAG_SETS = {
    "hotpotqa": "hotpotqa-1k",
    "2wikimultihopqa": "2wiki-1k",
    "musique": "musique-1k",
}
# Stop when more than this share of gold passages cannot be found in the
# pooled corpus: the qrels would then understate recall.
MAX_UNMATCHED = 0.02


def write_dataset(
    name: str,
    corpus: dict[str, str],
    queries: dict[str, str],
    qrels: dict[str, set[str]],
    answers: dict[str, list[str]] | None = None,
    titles: dict[str, str] | None = None,
) -> Path:
    root = DATA / name
    (root / "qrels").mkdir(parents=True, exist_ok=True)
    with (root / "corpus.jsonl").open("w", encoding="utf-8") as handle:
        for doc_id, text in corpus.items():
            title = titles.get(doc_id, doc_id) if titles else doc_id
            row = {"_id": doc_id, "title": title, "text": text}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (root / "queries.jsonl").open("w", encoding="utf-8") as handle:
        for qid, text in queries.items():
            row: dict[str, Any] = {"_id": qid, "text": text}
            if answers and qid in answers:
                row["metadata"] = {"answers": answers[qid]}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (root / "qrels" / "test.tsv").open("w", encoding="utf-8") as handle:
        handle.write("query-id\tcorpus-id\tscore\n")
        for qid, docs in qrels.items():
            for doc_id in sorted(docs):
                handle.write(f"{qid}\t{doc_id}\t1\n")
    print(
        f"[{name}] {len(corpus)} passages, {len(queries)} questions, "
        f"{sum(len(v) for v in qrels.values())} supporting facts -> {root}"
    )
    return root


@dataclass
class Converted:
    corpus: dict[str, str]
    titles: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, set[str]]
    answers: dict[str, list[str]]
    matched: int
    missed: int


def _key(title: str, text: str) -> str:
    """Match a gold paragraph to a corpus row whatever the spacing."""
    squashed = re.sub(r"\s+", "", text).lower()
    return f"{title.strip().lower()}\n{squashed}"


def _paragraphs(question: dict[str, Any]) -> list[tuple[str, str, bool]]:
    """(title, text, is_supporting) for every candidate paragraph of a question.

    MuSiQue lists ``paragraphs`` with an ``is_supporting`` flag. HotpotQA and
    2WikiMultiHopQA list ``context`` as ``[title, [sentences]]`` pairs (or the
    Hugging Face column form) and name the gold titles in ``supporting_facts``.
    """
    if "paragraphs" in question:
        return [
            (
                str(p.get("title", "")),
                str(p.get("paragraph_text") or p.get("text") or ""),
                bool(p.get("is_supporting")),
            )
            for p in question["paragraphs"]
        ]
    context = question.get("context") or []
    if isinstance(context, dict):  # Hugging Face column form
        pairs = list(zip(context["title"], context["sentences"], strict=False))
    else:
        pairs = [(item[0], item[1]) for item in context]
    facts = question.get("supporting_facts") or []
    if isinstance(facts, dict):
        gold = set(facts["title"])
    else:
        gold = {fact[0] for fact in facts}
    out = []
    for title, sentences in pairs:
        text = sentences if isinstance(sentences, str) else "".join(sentences)
        out.append((str(title), text, title in gold))
    return out


def _answers(question: dict[str, Any]) -> list[str]:
    answers = question.get("answer")
    found = [answers] if isinstance(answers, str) else list(answers or [])
    found += list(question.get("answer_aliases") or [])
    return list(dict.fromkeys(str(a) for a in found if str(a).strip()))


def convert_hipporag(
    questions: Iterable[dict[str, Any]],
    corpus_rows: Iterable[dict[str, Any]],
    limit: int = 1000,
) -> Converted:
    """Turn HippoRAG 2 question and corpus files into BEIR maps.

    Passage ids are the title, with a number added when two different passages
    share a title. Questions with no gold passage in the corpus are dropped and
    counted in ``missed``.
    """
    corpus: dict[str, str] = {}
    titles: dict[str, str] = {}
    by_key: dict[str, str] = {}
    for row in corpus_rows:
        title = str(row.get("title", ""))
        text = str(row.get("text") or row.get("paragraph_text") or "")
        key = _key(title, text)
        if key in by_key:
            continue
        doc_id = title or f"p{len(corpus)}"
        n = 2
        while doc_id in corpus:
            doc_id = f"{title} ({n})"
            n += 1
        corpus[doc_id] = text
        titles[doc_id] = title
        by_key[key] = doc_id

    queries: dict[str, str] = {}
    qrels: dict[str, set[str]] = {}
    answers: dict[str, list[str]] = {}
    matched = missed = 0
    for index, question in enumerate(questions):
        if len(queries) >= limit:
            break
        qid = str(question.get("id") or question.get("_id") or index)
        gold: set[str] = set()
        for title, text, supporting in _paragraphs(question):
            if not supporting:
                continue
            doc_id = by_key.get(_key(title, text))
            if doc_id is None:
                missed += 1
            else:
                matched += 1
                gold.add(doc_id)
        if not gold:
            continue
        queries[qid] = str(question["question"])
        qrels[qid] = gold
        answers[qid] = _answers(question)
    return Converted(corpus, titles, queries, qrels, answers, matched, missed)


def _load_json(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:  # JSON lines
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def _show(label: str, data: Any) -> None:
    first = data[0] if isinstance(data, list) and data else data
    sample = json.dumps(first, ensure_ascii=False)[:1500]
    size = len(data) if isinstance(data, list) else "?"
    print(f"[probe] {label}: {type(data).__name__} of {size}; first record:\n{sample}\n")


def build_hipporag(stem: str, limit: int, probe: bool = False) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    revision = HfApi().dataset_info(HIPPORAG_REPO).sha
    files = {}
    for part in (stem, f"{stem}_corpus"):
        files[part] = Path(
            hf_hub_download(HIPPORAG_REPO, f"{part}.json", repo_type="dataset", revision=revision)
        )
    questions = _load_json(files[stem])
    corpus_rows = _load_json(files[f"{stem}_corpus"])
    if probe:
        _show(f"{stem}.json", questions)
        _show(f"{stem}_corpus.json", corpus_rows)
        return

    data = convert_hipporag(questions, corpus_rows, limit)
    matched, missed = data.matched, data.missed
    share = missed / max(1, matched + missed)
    print(f"[{stem}] gold passages matched {matched}, missed {missed} ({share:.1%})")
    if share > MAX_UNMATCHED:
        raise RuntimeError(f"{stem}: {share:.1%} of gold passages are not in the corpus")
    name = HIPPORAG_SETS[stem]
    root = write_dataset(name, data.corpus, data.queries, data.qrels, data.answers, data.titles)
    source = {
        "repo": HIPPORAG_REPO,
        "revision": revision,
        "files": {
            f"{part}.json": hashlib.sha256(path.read_bytes()).hexdigest()
            for part, path in files.items()
        },
        "questions": len(data.queries),
        "passages": len(data.corpus),
        "gold_matched": matched,
        "gold_missed": missed,
        "protocol": "HippoRAG 2: 1,000 dev questions, corpus pooled from their candidates",
    }
    (root / "SOURCE.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")


def build_hotpot(limit: int) -> None:
    from datasets import load_dataset

    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"validation[:{limit}]")
    corpus: dict[str, str] = {}
    queries: dict[str, str] = {}
    qrels: dict[str, set[str]] = {}

    for row in dataset:
        qid = str(row["id"])
        queries[qid] = row["question"]
        context = row["context"]
        for title, sentences in zip(context["title"], context["sentences"], strict=False):
            corpus.setdefault(title, " ".join(sentences))
        supporting: set[str] = set()
        facts = row["supporting_facts"]
        for title in facts["title"]:
            if title in corpus:
                supporting.add(title)
        if supporting:
            qrels[qid] = supporting

    write_dataset("hotpotqa-mini", corpus, queries, qrels)


def build_musique(limit: int) -> None:
    from datasets import load_dataset

    dataset = load_dataset("dgslibisey/MuSiQue", split="validation")
    corpus: dict[str, str] = {}
    queries: dict[str, str] = {}
    qrels: dict[str, set[str]] = {}
    seen = 0

    for row in dataset:
        if seen >= limit:
            break
        paragraphs = row.get("paragraphs") or []
        if not paragraphs:
            continue
        qid = str(row["id"])
        queries[qid] = row["question"]
        supporting: set[str] = set()
        for para in paragraphs:
            title = str(para.get("title") or para.get("idx"))
            text = para.get("paragraph_text") or " ".join(
                s.get("sentence_text", "") for s in para.get("sentences", [])
            )
            corpus.setdefault(title, text)
            if para.get("is_supporting"):
                supporting.add(title)
        if supporting:
            qrels[qid] = supporting
            seen += 1

    write_dataset("musique-mini", corpus, queries, qrels)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sets",
        default="hotpotqa,2wikimultihopqa,musique",
        help="HippoRAG 2 sets to build (empty for none)",
    )
    parser.add_argument("--limit", type=int, default=1000, help="questions per 1k set")
    parser.add_argument("--probe", action="store_true", help="print the file formats and stop")
    parser.add_argument("--hotpot", type=int, default=0, help="questions for hotpotqa-mini")
    parser.add_argument("--musique", type=int, default=0, help="questions for musique-mini")
    args = parser.parse_args()

    failed = False
    for stem in [s for s in args.sets.split(",") if s]:
        if stem not in HIPPORAG_SETS:
            parser.error(f"unknown set {stem!r}; choose from {', '.join(HIPPORAG_SETS)}")
        try:
            build_hipporag(stem, args.limit, probe=args.probe)
        except Exception as exc:
            print(f"{stem} preparation failed: {exc}")
            failed = True

    if args.hotpot:
        try:
            build_hotpot(args.hotpot)
        except Exception as exc:
            print(f"HotpotQA preparation failed: {exc}")
    if args.musique:
        try:
            build_musique(args.musique)
        except Exception as exc:
            print(f"MuSiQue preparation failed: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
