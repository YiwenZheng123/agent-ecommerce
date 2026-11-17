"""Runs the workflow graph once per chat turn over the checkpointer (spec 5.3, 5.4, 9, 10)."""

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.graph.state import turn_input
from app.knowledge.citations import Citation
from app.repositories.messages import MessageRepository
from app.services.chat_service import Citations, TextDelta, ToolStatus
from app.tools.registry import ToolRegistry


@dataclass(frozen=True)
class Options:
    """Suggested follow-ups for the turn (subset of ["human", "ticket"]); sent before `done`."""

    options: list[str]


GraphEvent = TextDelta | ToolStatus | Citations | Options


def last_assistant_reply(messages: list[AnyMessage]) -> str:
    """Text of the last AIMessage without tool calls (the previous turn's final reply), or ""."""
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not message.tool_calls:
            return message.text
    return ""


def to_event(data: dict[str, Any]) -> GraphEvent | None:
    """Map one custom stream payload (see app.graph.state.emit) to a typed event; unknown types are dropped."""
    kind = data.get("type")
    if kind == "delta":
        return TextDelta(data["text"])
    if kind == "tool":
        return ToolStatus(data["call_id"], data["name"], data["status"], data["ok"])
    if kind == "citations":
        return Citations([Citation(**item) for item in data["items"]])
    if kind == "options":
        return Options(list(data["options"]))
    return None


class GraphRunner:
    def __init__(
        self,
        graph: CompiledStateGraph,
        registry: ToolRegistry,
        session_factory: async_sessionmaker[AsyncSession],
        messages: MessageRepository,
        max_results: int,
    ) -> None:
        self._graph = graph
        self._registry = registry
        self._session_factory = session_factory
        self._messages = messages
        self._max_results = max_results
        # One lock per conversation: turns of the same thread never interleave on the checkpoint.
        self._locks: dict[int, asyncio.Lock] = {}

    async def stream_turn(self, conversation_id: int, message: str, *, user_id: str) -> AsyncIterator[GraphEvent]:
        lock = self._locks.setdefault(conversation_id, asyncio.Lock())
        async with lock:
            config: dict[str, Any] = {
                "configurable": {"thread_id": str(conversation_id), "turn_started": time.monotonic()}
            }
            snapshot = await self._graph.aget_state(config)
            prev_ai_message = last_assistant_reply(snapshot.values.get("messages", []))
            # New input always starts a fresh run from START, even after a failed or cancelled turn;
            # `messages` is only written by log_turn, so an unfinished turn leaves no history behind.
            stream = self._graph.astream(
                turn_input(conversation_id, user_id, message, prev_ai_message),
                config,
                stream_mode="custom",
                subgraphs=True,  # the agent subgraph's events only reach the parent stream with this
                version="v2",
            )
            # aclosing: a closed/cancelled consumer stops the graph run before the lock is released.
            async with aclosing(stream):
                async for part in stream:
                    event = to_event(part["data"])
                    if event is not None:
                        yield event
