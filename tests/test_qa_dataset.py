"""Tests for the reference QA dataset loader.

Uses a synthetic BEIRDataset so no download or network is needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from neuralsearch.eval.qa_dataset import (
    QAItem,
    _best_answer_span,
    from_beir,
    load_jsonl,
    save_jsonl,
)


@dataclass
class FakeBEIRDataset:
    """Minimal stand-in for BEIRDataset with corpus, queries and qrels."""

    name: str = "scifact"
    split: str = "test"
    corpus: dict[str, dict[str, str]] = field(default_factory=dict)
    queries: dict[str, str] = field(default_factory=dict)
    qrels: dict[str, dict[str, int]] = field(default_factory=dict)

    def corpus_texts(self) -> tuple[list[str], list[str]]:
        ids = list(self.corpus)
        texts = [f"{d.get('title', '')} {d.get('text', '')}".strip() for d in self.corpus.values()]
        return ids, texts

    def text(self, doc_id: str) -> str:
        doc = self.corpus[doc_id]
        title = (doc.get("title") or "").strip()
        body = (doc.get("text") or "").strip()
        return f"{title} {body}".strip() if title else body

    def filtered_qrels(self) -> dict[str, dict[str, int]]:
        return dict(self.qrels)


def _make_beir() -> FakeBEIRDataset:
    return FakeBEIRDataset(
        corpus={
            "d1": {
                "title": "Aspirin study",
                "text": "aspirin reduces the risk of heart attack in adults. the trial was large.",
            },
            "d2": {
                "title": "Statins paper",
                "text": "statins lower cholesterol and reduce cardiovascular events.",
            },
            "d3": {
                "title": "Penguin paper",
                "text": "penguins live in the antarctic and eat fish.",
            },
        },
        queries={
            "q1": "does aspirin reduce heart attack risk",
            "q2": "do statins lower cholesterol",
            "q3": "do penguins live in the arctic",
        },
        qrels={
            "q1": {"d1": 1, "d2": 0},
            "q2": {"d2": 2},
            "q3": {"d3": 0},  # no relevant doc (grade 0) -> refusal exercise
        },
    )


def test_best_answer_span_picks_query_matching_sentence() -> None:
    text = (
        "unrelated intro sentence. "
        "aspirin reduces the risk of heart attack in adults. "
        "another line."
    )
    span = _best_answer_span(text, "aspirin heart attack")
    assert "aspirin" in span and "heart attack" in span


def test_best_answer_span_falls_back_to_first_sentence() -> None:
    text = "just some text with no matching terms at all."
    span = _best_answer_span(text, "zzz query qqq")
    assert span == "just some text with no matching terms at all."


def test_from_beir_builds_qa_pairs() -> None:
    beir = _make_beir()
    qa = from_beir(beir)  # type: ignore[arg-type]
    assert qa.name == "scifact"
    assert qa.source == "beir:scifact:test"
    assert len(qa) == 3
    by_qid = {item.qid: item for item in qa.items}
    assert by_qid["q1"].question == "does aspirin reduce heart attack risk"
    assert "aspirin" in by_qid["q1"].answers[0]
    assert by_qid["q1"].relevant_docs == {"d1"}
    assert by_qid["q1"].label == 1
    assert by_qid["q2"].relevant_docs == {"d2"}
    assert by_qid["q2"].label == 2
    # q3 has only a grade-0 qrel, so no relevant docs and no answers.
    assert by_qid["q3"].relevant_docs == set()
    assert by_qid["q3"].answers == []
    assert by_qid["q3"].label is None


def test_from_beir_limits_queries() -> None:
    beir = _make_beir()
    qa = from_beir(beir, max_queries=2)  # type: ignore[arg-type]
    assert len(qa) == 2


def test_save_and_load_jsonl_roundtrip(tmp_path: Path) -> None:
    beir = _make_beir()
    qa = from_beir(beir)  # type: ignore[arg-type]
    path = tmp_path / "qa.jsonl"
    save_jsonl(qa, str(path))
    loaded = load_jsonl(str(path), name="scifact")
    assert loaded.name == "scifact"
    assert len(loaded) == len(qa)
    assert [item.qid for item in loaded.items] == [item.qid for item in qa.items]
    assert loaded.items[0].answers == qa.items[0].answers
    assert loaded.items[0].relevant_docs == qa.items[0].relevant_docs


def test_qa_dataset_with_answers() -> None:
    beir = _make_beir()
    qa = from_beir(beir)  # type: ignore[arg-type]
    answered = qa.with_answers()
    assert len(answered) == 2
    assert all(item.answers for item in answered)


def test_qa_item_as_dict() -> None:
    item = QAItem(qid="q1", question="q?", answers=["a"], relevant_docs={"d1"}, label=1)
    d = item.__dict__
    assert d["qid"] == "q1"
    assert d["answers"] == ["a"]
    assert d["relevant_docs"] == {"d1"}


def test_qa_dataset_as_dict() -> None:
    beir = _make_beir()
    qa = from_beir(beir)  # type: ignore[arg-type]
    d = qa.as_dict()
    assert d["name"] == "scifact"
    assert d["queries"] == 3
    assert d["answered"] == 2
    assert len(d["items"]) == 3


def test_from_beir_answer_documents_are_sorted_not_set_order() -> None:
    beir = FakeBEIRDataset(
        corpus={
            "d9": {"text": "aspirin reduces heart attack risk."},
            "d1": {"text": "aspirin thins the blood."},
            "d5": {"text": "aspirin helps some patients."},
        },
        queries={"q1": "aspirin heart attack"},
        qrels={"q1": {"d9": 1, "d1": 1, "d5": 1}},
    )
    qa = from_beir(beir, answers_per_query=1)  # type: ignore[arg-type]
    assert qa.items[0].answers == ["aspirin thins the blood."]
    # All relevant documents are still recorded in sorted order in the export.
    assert qa.as_dict()["items"][0]["relevant_docs"] == ["d1", "d5", "d9"]
