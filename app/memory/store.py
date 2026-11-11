from collections.abc import Sequence
from typing import Protocol

from langchain_core.messages import BaseMessage


class SessionStore(Protocol):
    def get(self, session_id: str) -> list[BaseMessage]:
        """Return a copy of the session history (empty if unknown)."""
        ...

    def append(self, session_id: str, messages: Sequence[BaseMessage]) -> None:
        """Append messages to the session history."""
        ...


class InMemorySessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, list[BaseMessage]] = {}

    def get(self, session_id: str) -> list[BaseMessage]:
        return list(self._sessions.get(session_id, []))

    def append(self, session_id: str, messages: Sequence[BaseMessage]) -> None:
        self._sessions.setdefault(session_id, []).extend(messages)
