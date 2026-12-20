"""Tests for multi-turn conversation sessions."""

from __future__ import annotations

import threading
from typing import Any

from neuralsearch.rag.answer import Answer, Evidence
from neuralsearch.rag.conversation import ConversationManager


class _StubAnswerer:
    def __init__(self) -> None:
        self.retrievers = {"hybrid": object()}
        self.queries: list[str] = []
        self.gate: threading.Event | None = None
        self.started: threading.Event | None = None
        self.calls = 0

    def answer(self, query: str, mode: str | None = None, k: int = 20) -> Answer:
        self.calls += 1
        self.queries.append(query)
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            assert self.gate.wait(timeout=5)
        return Answer(
            query=query,
            mode=mode or "hybrid",
            answer=f"answer {self.calls} [1]",
            method="extractive",
            evidence=[
                Evidence(
                    marker=1,
                    doc_id="d1",
                    rank=1,
                    score=1.0,
                    text="aspirin reduces heart attack risk",
                )
            ],
            coverage=1.0,
            cited=[1],
        )


def test_second_turn_sees_context_of_first() -> None:
    answerer = _StubAnswerer()
    manager = ConversationManager(answerer, max_turns=5)
    first = manager.answer("s1", "does aspirin help?", mode="hybrid")
    second = manager.answer("s1", "what are its side effects?")
    assert first.index == 0
    assert second.index == 1
    assert answerer.queries[0] == "does aspirin help?"
    assert "Q: does aspirin help?" in answerer.queries[1]
    assert "A: answer 1 [1]" in answerer.queries[1]
    assert "what are its side effects?" in answerer.queries[1]
    history = manager.history("s1")
    assert history is not None and len(history) == 2
    assert [t.index for t in history] == [0, 1]
    assert manager.stats()["total_turns"] == 2


def test_rolling_window_and_ttl_expiry() -> None:
    answerer = _StubAnswerer()
    manager = ConversationManager(answerer, max_turns=2, idle_ttl_s=10.0)
    for i in range(3):
        manager.answer("s1", f"q{i}")
    history = manager.history("s1")
    assert history is not None and [t.question for t in history] == ["q1", "q2"]
    # Force the session stale: the next call expires it before answering.
    manager._sessions["s1"].last_access -= 100.0
    manager.answer("s1", "fresh")
    history = manager.history("s1")
    assert history is not None and [t.question for t in history] == ["fresh"]
    assert history[0].index == 0


def test_delete_and_missing_sessions() -> None:
    manager = ConversationManager(_StubAnswerer())
    assert manager.history("missing") is None
    manager.answer("s1", "q")
    assert manager.sessions() == ["s1"]
    assert manager.delete("s1") is True
    assert manager.delete("s1") is False
    assert manager.history("s1") is None


def test_session_deleted_during_answer_still_returns_turn() -> None:
    answerer = _StubAnswerer()
    manager = ConversationManager(answerer)
    manager.answer("s1", "seed")  # create the session
    manager.delete("s1")
    answerer.started = threading.Event()
    answerer.gate = threading.Event()

    result: dict[str, Any] = {}

    def work() -> None:
        result["turn"] = manager.answer("s1", "in flight")

    thread = threading.Thread(target=work)
    thread.start()
    assert answerer.started.wait(timeout=5)
    manager.delete("s1")
    answerer.gate.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    turn = result["turn"]
    assert turn.question == "in flight"
    assert turn.index == 0
    assert manager.history("s1") is None

    # A session created during the call is also not resurrected by a delete.
    answerer.started = threading.Event()
    answerer.gate = threading.Event()
    result.clear()
    thread = threading.Thread(target=lambda: result.setdefault("turn", manager.answer("s2", "q")))
    thread.start()
    assert answerer.started.wait(timeout=5)
    manager.delete("s2")
    answerer.gate.set()
    thread.join(timeout=5)
    assert result["turn"].question == "q"
    assert manager.history("s2") is None
