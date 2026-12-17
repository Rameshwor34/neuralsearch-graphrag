"""The HippoRAG 2 converter, on records shaped like the published files."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "prepare_multihop", ROOT / "scripts" / "prepare_multihop.py"
)
prep = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules["prepare_multihop"] = prep  # dataclasses look the module up
spec.loader.exec_module(prep)


CORPUS = [
    {"title": "Ada Lovelace", "text": "Ada Lovelace wrote the first program."},
    {"title": "Charles Babbage", "text": "Babbage designed the Analytical Engine."},
    {"title": "Ada Lovelace", "text": "She was the daughter of Lord Byron."},
    {"title": "Ada Lovelace", "text": "Ada Lovelace wrote the first program."},  # duplicate
]


def test_hotpot_style_context_matches_gold_whatever_the_spacing():
    question = {
        "_id": "h1",
        "question": "Who designed the engine Ada programmed?",
        "answer": "Charles Babbage",
        "context": [
            ["Ada Lovelace", ["Ada Lovelace wrote ", "the first program."]],
            ["Charles Babbage", ["Babbage designed the Analytical Engine."]],
        ],
        "supporting_facts": [["Ada Lovelace", 0], ["Charles Babbage", 0]],
    }
    out = prep.convert_hipporag([question], CORPUS)
    assert len(out.corpus) == 3
    assert out.qrels == {"h1": {"Ada Lovelace", "Charles Babbage"}}
    assert out.answers == {"h1": ["Charles Babbage"]}
    assert (out.matched, out.missed) == (2, 0)
    assert out.titles["Ada Lovelace (2)"] == "Ada Lovelace"


def test_musique_style_paragraphs_and_aliases():
    question = {
        "id": "m1",
        "question": "Whose daughter wrote the first program?",
        "answer": "Lord Byron",
        "answer_aliases": ["Byron"],
        "paragraphs": [
            {
                "idx": 0,
                "title": "Ada Lovelace",
                "paragraph_text": "She was the daughter of Lord Byron.",
                "is_supporting": True,
            },
            {
                "idx": 1,
                "title": "Charles Babbage",
                "paragraph_text": "Babbage designed the Analytical Engine.",
                "is_supporting": False,
            },
            {
                "idx": 2,
                "title": "Nowhere",
                "paragraph_text": "Not in the corpus.",
                "is_supporting": True,
            },
        ],
    }
    out = prep.convert_hipporag([question], CORPUS)
    assert out.qrels == {"m1": {"Ada Lovelace (2)"}}
    assert out.answers["m1"] == ["Lord Byron", "Byron"]
    assert (out.matched, out.missed) == (1, 1)


def test_questions_without_gold_are_dropped_and_limit_holds():
    lonely = {"id": "x", "question": "?", "answer": "", "paragraphs": []}
    good = {
        "id": f"q{0}",
        "question": "q",
        "answer": "a",
        "paragraphs": [
            {
                "title": "Charles Babbage",
                "paragraph_text": "Babbage designed the Analytical Engine.",
                "is_supporting": True,
            }
        ],
    }
    out = prep.convert_hipporag([lonely, good, {**good, "id": "q1"}], CORPUS, limit=1)
    assert list(out.queries) == ["q0"]


def test_write_dataset_keeps_titles_and_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "DATA", tmp_path)
    root = prep.write_dataset(
        "demo",
        {"A (2)": "text"},
        {"q": "question"},
        {"q": {"A (2)"}},
        {"q": ["yes"]},
        {"A (2)": "A"},
    )
    doc = json.loads((root / "corpus.jsonl").read_text().splitlines()[0])
    query = json.loads((root / "queries.jsonl").read_text().splitlines()[0])
    assert doc == {"_id": "A (2)", "title": "A", "text": "text"}
    assert query["metadata"] == {"answers": ["yes"]}
    assert "q\tA (2)\t1" in (root / "qrels" / "test.tsv").read_text()
