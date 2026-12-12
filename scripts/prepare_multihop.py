"""Build small BEIR-format multi-hop sets from HotpotQA and MuSiQue.

Each question ships with its distractor paragraphs. We keep only those
paragraphs, so the corpus stays small enough to build a graph in minutes while
the questions keep their real multi-hop structure: the answer needs facts from
two or more paragraphs that share few query terms.

Writes ``data/beir/<name>/`` in BEIR layout, so ``load_beir`` reads it with no
extra code. Gold supporting paragraphs become qrels rows.

    python scripts/prepare_multihop.py --hotpot 300 --musique 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "beir"


def write_dataset(
    name: str,
    corpus: dict[str, str],
    queries: dict[str, str],
    qrels: dict[str, set[str]],
) -> Path:
    root = DATA / name
    (root / "qrels").mkdir(parents=True, exist_ok=True)
    with (root / "corpus.jsonl").open("w", encoding="utf-8") as handle:
        for doc_id, text in corpus.items():
            handle.write(json.dumps({"_id": doc_id, "title": doc_id, "text": text}) + "\n")
    with (root / "queries.jsonl").open("w", encoding="utf-8") as handle:
        for qid, text in queries.items():
            handle.write(json.dumps({"_id": qid, "text": text}) + "\n")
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
            text = (
                para.get("paragraph_text")
                or " ".join(s.get("sentence_text", "") for s in para.get("sentences", []))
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
    parser.add_argument("--hotpot", type=int, default=300)
    parser.add_argument("--musique", type=int, default=0)
    args = parser.parse_args()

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
