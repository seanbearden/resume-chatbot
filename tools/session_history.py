"""Per-visitor chat history backends: a signed Flask cookie in production, memory in tests."""

from __future__ import annotations

from typing import Any


class InMemoryHistory:
    """Same interface, for tests and local runs without AWS."""

    def __init__(self) -> None:
        self._msgs: list[dict] = []

    def messages(self) -> list[dict]:
        return list(self._msgs)

    def add_turn(self, query: str, answer: str) -> None:
        self._msgs += [{"role": "user", "content": query}, {"role": "assistant", "content": answer}]


class CookieHistory:
    """History kept in Flask's signed session cookie: no database to run.

    Keeps the last ``max_turns`` exchanges, each side truncated, so the cookie stays
    well under the browser's ~4 KB limit.
    """

    def __init__(self, session: Any, max_turns: int = 3, max_chars: int = 500):
        self.session = session
        self.max_turns = max_turns
        self.max_chars = max_chars

    def messages(self) -> list[dict]:
        out = []
        for q, a in self.session.get("history", []):
            out += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        return out

    def add_turn(self, query: str, answer: str) -> None:
        history = list(self.session.get("history", []))
        history.append([query[: self.max_chars], answer[: self.max_chars]])
        self.session["history"] = history[-self.max_turns:]
