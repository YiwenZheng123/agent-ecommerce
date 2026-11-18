"""Runs the workflow graph once per chat turn over the checkpointer (spec 5.3, 5.4, 9, 10)."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.graph.state import turn_input
from app.knowledge.citations import Citation
from app.repositories.messages import MessageRepository
from app.services.chat_service import Citations, TextDelta, ToolStatus
from app.tools.registry import ToolContext, ToolRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Options:
    """Suggested follow-ups for the turn (subset of ["human", "ticket"]); sent before `done`."""

    options: list[str]


@dataclass(frozen=True)
class TicketOutcome:
    """Result of the user-triggered ticket button (spec 8.4)."""

    status: Literal["created", "no_option", "failed"]
    ticket_no: str | None = None
    ticket_type: str | None = None
    existing: bool = False
    error: str | None = None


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
            # log_turn is the only node that writes the history (resolve_reference merely initialises `messages`
            # to [] on a first turn), so an unfinished turn leaves no history behind.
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

    async def create_ticket(self, conversation_id: int, user_id: str) -> TicketOutcome:
        """Create the ticket the last turn offered; the offer is consumed on success (spec 8.4)."""
        async with self._locks.setdefault(conversation_id, asyncio.Lock()):
            config: dict[str, Any] = {"configurable": {"thread_id": str(conversation_id)}}
            snapshot = await self._graph.aget_state(config)
            if snapshot.next:  # a turn that never finished: its offer is not in history
                return TicketOutcome("no_option")
            values = snapshot.values
            draft = values.get("ticket_draft")
            if "ticket" not in values.get("human_options", []) or draft is None:
                return TicketOutcome("no_option")
            call = {
                "id": "ticket_button",
                "name": "create_ticket",
                "args": {"description": draft["description"], "ticket_type": draft["ticket_type"]},
                "type": "tool_call",
            }
            context = ToolContext(conversation_id, self._session_factory, self._max_results, user_id, None)
            result = await self._registry.execute(call, context)
            payload = json.loads(result.content)
            if not result.ok:
                return TicketOutcome("failed", error=payload.get("error"))
            ticket_no = payload["ticket_no"]
            existing = bool(payload.get("existing"))
            reply = AIMessage(
                f"Your open support ticket {ticket_no} already covers this conversation."
                if existing
                else f"A support ticket {ticket_no} has been created for this conversation."
            )
            # The ticket is already committed: a failed follow-up write must not turn this into an error.
            # History goes to MySQL first; the checkpoint (which clears the options) only follows a successful
            # write, so a retry hits create_ticket's idempotent "existing" path instead of a 409 or a duplicate.
            try:
                await self._messages.append_turn(conversation_id, [reply])
                # State has no reducers: write the full history. as_node="log_turn" is the node that owns `messages`.
                await self._graph.aupdate_state(
                    config,
                    {"messages": [*values.get("messages", []), reply], "human_options": [], "ticket_draft": None},
                    as_node="log_turn",
                )
            except Exception as exc:
                # Class only: messages and exception text may hold user data.
                logger.error("Ticket %s created but recording it failed with %s", ticket_no, type(exc).__name__)
            return TicketOutcome(
                "created", ticket_no, payload["ticket_type"], existing=existing
            )
