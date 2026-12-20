"""Conversation sessions: stateful multi-turn Q&A over the retrieval stack.

Each session keeps a rolling window of previous question-answer pairs so a
follow-up can refer to earlier answers ("what about that drug?"). Sessions are
keyed by a client-supplied ``session_id`` and expire after idle timeout.

This is the missing piece for a production RAG application: every query today is
stateless, so a user cannot continue a conversation across requests.

Examples::

    from neuralsearch.rag.conversation import ConversationManager

    mgr = ConversationManager(answerer, max_turns=5, idle_ttl_s=600)
    turn = mgr.answer("session-1", "which drug treats the disease that X causes?", mode="hybrid")
    turn2 = mgr.answer("session-1", "and what are its side effects?", mode="hybrid")
    # turn2 sees turn1's answer in its context.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from neuralsearch.rag.answer import Answer, Answerer


@dataclass
class ConversationTurn:
    """One question-answer exchange within a session."""

    question: str
    answer: Answer
    index: int


@dataclass
class ConversationSession:
    """A session: id, recent turns, and last-access time."""

    session_id: str
    turns: list[ConversationTurn] = field(default_factory=list)
    last_access: float = field(default_factory=time.time)

    def touch(self) -> None:
        self.last_access = time.time()


class ConversationManager:
    """Stateful multi-turn Q&A with a rolling context window."""

    def __init__(
        self,
        answerer: Answerer,
        max_turns: int = 5,
        idle_ttl_s: float = 600.0,
        label: str = "conversation",
    ) -> None:
        self.answerer = answerer
        self.max_turns = max(1, max_turns)
        self.idle_ttl_s = idle_ttl_s
        self.label = label
        self._lock = threading.Lock()
        self._sessions: dict[str, ConversationSession] = {}

    def _context(self, session_id: str) -> str:
        """Build a context string from the session's recent turns."""
        session = self._sessions.get(session_id)
        if not session or not session.turns:
            return ""
        parts: list[str] = []
        for turn in session.turns[-self.max_turns :]:
            parts.append(f"Q: {turn.question}")
            parts.append(f"A: {turn.answer.answer}")
        return "\n".join(parts)

    def _expire(self, now: float | None = None) -> None:
        now = now or time.time()
        dead = [sid for sid, s in self._sessions.items() if now - s.last_access > self.idle_ttl_s]
        for sid in dead:
            del self._sessions[sid]

    def answer(
        self,
        session_id: str,
        question: str,
        mode: str | None = None,
        k: int = 20,
    ) -> ConversationTurn:
        """Answer within a session, using previous turns as context."""
        with self._lock:
            self._expire()
            session = self._sessions.get(session_id)
            if session is None:
                session = ConversationSession(session_id=session_id)
                self._sessions[session_id] = session
            context = self._context(session_id)
            session.touch()

        # The context is captured above; run the answerer outside the lock so
        # concurrent sessions don't serialize on retrieval.
        mode = mode or (
            "hybrid"
            if "hybrid" in self.answerer.retrievers
            else next(iter(self.answerer.retrievers))
        )
        full_question = f"{context}\n\nQ: {question}" if context else question
        answer = self.answerer.answer(full_question, mode=mode, k=k)

        # The session can be deleted or expire while the answer is generated.
        # The caller still receives its turn; it is only recorded if the session
        # is still present, so a deleted session is never resurrected.
        with self._lock:
            session = self._sessions.get(session_id)
            index = len(session.turns) if session is not None else 0
            turn = ConversationTurn(question=question, answer=answer, index=index)
            if session is not None:
                session.turns.append(turn)
                if len(session.turns) > self.max_turns:
                    session.turns = session.turns[-self.max_turns :]
                session.touch()
        return turn

    def history(self, session_id: str) -> list[ConversationTurn] | None:
        """The session's recent turns, or None if the session does not exist."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            return list(session.turns)

    def delete(self, session_id: str) -> bool:
        """Remove a session. Returns True if it existed."""
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def sessions(self) -> list[str]:
        """All active session ids."""
        with self._lock:
            self._expire()
            return list(self._sessions)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._expire()
            return {
                "backend": "conversation",
                "sessions": len(self._sessions),
                "max_turns": self.max_turns,
                "idle_ttl_s": self.idle_ttl_s,
                "total_turns": sum(len(s.turns) for s in self._sessions.values()),
            }
