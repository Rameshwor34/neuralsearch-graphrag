"""SQuAD-style answer metrics and the reference-answer path through the RAG scorer."""

from __future__ import annotations

import json

import pytest

from neuralsearch.data.beir import load_beir
from neuralsearch.eval import answers as am
from neuralsearch.rag.answer import Answer, Evidence
from neuralsearch.rag.evaluate import score_answer, summarise


def test_normalisation_matches_the_squad_script():
    assert am.normalize_answer("The  Eiffel-Tower!") == "eiffeltower"
    assert am.normalize_answer("An apple, a day") == "apple day"


def test_exact_match_and_f1():
    assert am.exact_match("the Beatles", "Beatles") == 1.0
    assert am.token_f1("John Lennon", "Lennon") == pytest.approx(2 / 3)
    assert am.token_f1("Paul", "John Lennon") == 0.0
    assert am.token_f1("yes", "no") == 0.0
    assert am.token_f1("", "") == 1.0
    assert am.best(am.exact_match, "Byron", ["Lord Byron", "Byron"]) == 1.0
    assert am.best(am.exact_match, "x", []) == 0.0


def test_answer_recall_needs_whole_words():
    texts = ["Ada was the daughter of Lord Byron.", "Babbage designed it."]
    assert am.answer_recall(["lord byron"], texts, k=1) == 1.0
    assert am.answer_recall(["Babbage"], texts, k=1) == 0.0
    assert am.answer_recall(["Babbage"], texts, k=2) == 1.0
    assert not am.answer_in_text(["Ron"], texts)  # inside "Byron" is not a match


def _answer(text: str, method: str = "extractive") -> Answer:
    evidence = [Evidence(marker=1, doc_id="d1", rank=1, score=1.0, text="Lord Byron was a poet.")]
    return Answer(
        query="q", mode="hybrid", answer=text, method=method, evidence=evidence, cited=[1]
    )


def test_score_answer_adds_reference_metrics_only_when_given():
    plain = score_answer(_answer("Lord Byron"), {"d1": 1})
    assert "em" not in plain and "f1" not in plain
    row = score_answer(_answer("Lord Byron [1]"), {"d1": 1}, ["Lord Byron"])
    assert row["em"] == 0.0 and row["f1"] == pytest.approx(0.8) and row["contains"] == 1.0
    assert row["answer_in_evidence"] is True
    summary = summarise([row, plain])
    assert summary["answer_queries"] == 1 and summary["f1"] == pytest.approx(0.8)
    assert "exact_match" not in summarise([plain])


def test_refusal_scores_zero():
    row = score_answer(Answer(query="q", mode="hybrid", answer="", method="none"), {}, ["x"])
    assert row["em"] == 0.0 and row["contains"] == 0.0 and row["answer_in_evidence"] is False


def test_load_beir_reads_answers(tmp_path):
    root = tmp_path / "beir" / "tiny"
    (root / "qrels").mkdir(parents=True)
    (root / "corpus.jsonl").write_text(json.dumps({"_id": "d", "title": "", "text": "t"}) + "\n")
    rows = [
        {"_id": "q1", "text": "a?", "metadata": {"answers": ["yes"]}},
        {"_id": "q2", "text": "b?"},
    ]
    (root / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (root / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td\t1\n")
    data = load_beir("tiny", data_dir=tmp_path, download=False)
    assert data.answers == {"q1": ["yes"]}
