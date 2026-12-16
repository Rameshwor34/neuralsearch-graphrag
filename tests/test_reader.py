"""The extractive reader picks the best span across passages."""

from __future__ import annotations

import pytest

from neuralsearch.rag.reader import ExtractiveReader


def fake_qa(question, contexts):
    return [
        {"answer": text.split()[0], "score": 0.9 if "Paris" in text else 0.1} for text in contexts
    ]


def test_reader_returns_the_highest_scoring_span():
    reader = ExtractiveReader(k=3, qa=fake_qa)
    reading = reader.read("Where?", ["Rome is old", "Paris is big", "Oslo is cold", "Paris again"])
    assert reading.answer == "Paris"
    assert reading.passage == 1


def test_reader_reads_only_k_passages_and_handles_none():
    seen = []

    def spy(question, contexts):
        seen.append(list(contexts))
        return fake_qa(question, contexts)

    reader = ExtractiveReader(k=2, max_chars=4, qa=spy)
    reader.read("q", ["Paris is big", "Rome", "Oslo"])
    assert seen == [["Pari", "Rome"]]
    assert reader.read("q", ["  ", ""]).passage == -1
    with pytest.raises(ValueError):
        ExtractiveReader(k=0)
