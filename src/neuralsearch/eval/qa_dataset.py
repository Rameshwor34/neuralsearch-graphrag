"""Reference question/answer pairs for answer-faithfulness evaluation.

BEIR ships relevance judgments, not reference answers, so this module builds
QA pairs from a BEIR dataset itself:

* ``question`` -- the query text (a SciFact claim, or any BEIR query)
* ``answers`` -- short spans taken from the documents the qrels mark relevant.
  For each relevant document we take the sentence that shares the most query
  terms (falling back to the first sentence), so a reference answer is always a
  verbatim slice of the corpus the answer layer can actually cite.
* ``relevant_docs`` -- doc_ids judged relevant (grade > 0)
* ``label`` -- the qrel grade when the set carries one (SciFact: 1 = SUPPORTS,
  2 = REFUTES, 0 = NEI), else None

The result is a faithfulness-ready labelled set: the answer layer should
produce an answer close to one of the reference spans, cite at least one
relevant document, and refuse only when no relevant document was retrieved.

Examples::

    from neuralsearch.data.beir import load_beir
    from neuralsearch.eval.qa_dataset import QADataset

    beir = load_beir("scifact", split="test")
    qa = QADataset.from_beir(beir, max_queries=200)
    print(len(qa.items), qa.source)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from neuralsearch.data.beir import BEIRDataset

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'-]+")


@dataclass
class QAItem:
    """One labelled question with reference answers and relevant documents."""

    qid: str
    question: str
    answers: list[str]
    relevant_docs: set[str] = field(default_factory=set)
    label: int | None = None
    source: str = "beir"


@dataclass
class QADataset:
    """A labelled question set ready for answer-faithfulness evaluation."""

    name: str
    source: str
    items: list[QAItem] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    def with_answers(self) -> list[QAItem]:
        """Items that have at least one reference answer."""
        return [item for item in self.items if item.answers]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "queries": len(self.items),
            "answered": len(self.with_answers()),
            "items": [
                {
                    "qid": item.qid,
                    "question": item.question,
                    "answers": item.answers,
                    "relevant_docs": sorted(item.relevant_docs),
                    "label": item.label,
                }
                for item in self.items
            ],
        }


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def _query_terms(text: str) -> set[str]:
    return {m.group(0).lower() for m in _WORD.finditer(text)}


def _best_answer_span(text: str, question: str) -> str:
    """A verbatim sentence of ``text`` that best matches ``question``."""
    sentences = _sentences(text)
    if not sentences:
        return text[:200]
    terms = _query_terms(question)
    if not terms:
        return sentences[0]
    best = sentences[0]
    best_score = -1.0
    for sentence in sentences:
        sterms = _query_terms(sentence)
        score = len(terms & sterms) / max(len(terms), 1)
        if score > best_score:
            best_score = score
            best = sentence
    return best


def from_beir(
    dataset: BEIRDataset,
    max_queries: int | None = None,
    answers_per_query: int = 1,
) -> QADataset:
    """Build QA pairs from a BEIR dataset.

    Each query becomes a question. Reference answers are sentences drawn from
    the documents its qrels mark relevant, so every answer is citable from the
    corpus. Queries with no relevant document get no answers and exercise the
    refusal path.
    """
    qrels = dataset.filtered_qrels()
    items: list[QAItem] = []
    qids = list(dataset.queries)
    if max_queries is not None:
        qids = qids[:max_queries]
    for qid in qids:
        question = dataset.queries.get(qid, "")
        rel = {
            doc_id
            for doc_id, grade in qrels.get(qid, {}).items()
            if grade > 0 and doc_id in dataset.corpus
        }
        answers: list[str] = []
        for doc_id in sorted(rel)[:answers_per_query]:
            text = dataset.text(doc_id)
            span = _best_answer_span(text, question)
            if span and span not in answers:
                answers.append(span)
        grade = None
        qrel = qrels.get(qid, {})
        if qrel:
            # One consistent grade: the maximum over relevant docs.
            grades = [g for g in qrel.values() if g > 0]
            grade = max(grades) if grades else None
        items.append(
            QAItem(
                qid=qid,
                question=question,
                answers=answers,
                relevant_docs=rel,
                label=grade,
            )
        )
    return QADataset(
        name=dataset.name,
        source=f"beir:{dataset.name}:{dataset.split}",
        items=items,
    )


def save_jsonl(dataset: QADataset, path: str) -> None:
    """Write the dataset as one JSON object per line."""
    import json

    with open(path, "w", encoding="utf-8") as fh:
        for item in dataset.items:
            fh.write(
                json.dumps(
                    {
                        "qid": item.qid,
                        "question": item.question,
                        "answers": item.answers,
                        "relevant_docs": sorted(item.relevant_docs),
                        "label": item.label,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def load_jsonl(path: str, name: str | None = None) -> QADataset:
    """Load a QA dataset previously written with :func:`save_jsonl`."""
    import json

    items: list[QAItem] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            items.append(
                QAItem(
                    qid=row["qid"],
                    question=row["question"],
                    answers=list(row["answers"]),
                    relevant_docs=set(row.get("relevant_docs", [])),
                    label=row.get("label"),
                )
            )
    return QADataset(
        name=name or path,
        source="jsonl",
        items=items,
    )
