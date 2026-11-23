"""Runs the workflow graph once per chat turn over the checkpointer (spec 5.3, 5.4, 9, 10)."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages import AIMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.graph.refund import PICKER_KIND
from app.graph.state import turn_input
from app.db.enums import TicketType
from app.knowledge.citations import Citation
from app.observability.langfuse import Tracing
from app.repositories.messages import MessageRepository
from app.repositories.tickets import TicketLimitError, TicketRepository
from app.schemas.chat import REFUND_REASONS
from app.services.chat_service import Citations, TextDelta, ToolStatus
from app.tools.definitions.ticket import LIMIT_MESSAGE
from app.tools.registry import UNAVAILABLE_MESSAGE, ToolContext, ToolRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Options:
    """Suggested follow-ups for the turn (subset of ["human", "ticket"]); sent before `done`."""

    options: list[str]


@dataclass(frozen=True)
class OrderPicker:
    """The order-picker card of a turn paused at pick_order (spec 8.1); sent before `done`."""

    orders: list[dict]
    allow_policy_only: bool
    reason: str


@dataclass(frozen=True)
class TurnDone:
    """End-of-stream marker of a finished turn: DB id of its last assistant message (None if none) and pooled ids."""

    message_id: int | None
    pool_ids: list[int]


@dataclass(frozen=True)
class Paused:
    """End-of-stream marker: the turn waits for an order selection via resume_turn."""


class NoPendingSelection(Exception):
    """resume_turn found no order-picker interrupt on the conversation (none, abandoned, or already resumed)."""


class OrderNotOffered(Exception):
    """resume_turn got an order id that the pending order picker did not offer."""


@dataclass(frozen=True)
class TicketOutcome:
    """Result of the user-triggered ticket or refund-ticket button (spec 8.4, 8.3)."""

    status: Literal["created", "no_option", "failed"]
    ticket_no: str | None = None
    ticket_type: str | None = None
    existing: bool = False
    error: str | None = None


GraphEvent = TextDelta | ToolStatus | Citations | Options | OrderPicker | Paused | TurnDone

PICK_ORDER = "pick_order"
# Root-span metadata of a turn (ch09): ids, labels and counts only, never user or answer text.
TRACE_METADATA = ("intent", "route", "gate", "evidence_confidence", "stop_reason", "agent_tokens")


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


def picker_of(snapshot: StateSnapshot) -> dict | None:
    """The pending pick_order interrupt value of a checkpoint snapshot, or None."""
    for task in snapshot.tasks:
        if task.name != PICK_ORDER:
            continue
        for pending in task.interrupts:
            if isinstance(pending.value, dict) and pending.value.get("kind") == PICKER_KIND:
                return pending.value
    return None


def is_offered(picker: dict, order_id: str | None) -> bool:
    """None (policy question only) is always allowed; an order id must be one of the offered orders."""
    return order_id is None or order_id in {o["order_id"] for o in picker["orders"]}


def thread_config(conversation_id: int) -> dict[str, Any]:
    return {"configurable": {"thread_id": str(conversation_id)}}


class GraphRunner:
    def __init__(
        self,
        graph: CompiledStateGraph,
        registry: ToolRegistry,
        session_factory: async_sessionmaker[AsyncSession],
        messages: MessageRepository,
        max_results: int,
        tracing: Tracing | None = None,
    ) -> None:
        self._graph = graph
        self._tracing = tracing or Tracing()
        self._registry = registry
        self._session_factory = session_factory
        self._messages = messages
        self._max_results = max_results
        # One lock per conversation: turns of the same thread never interleave on the checkpoint.
        self._locks: dict[int, asyncio.Lock] = {}

    def _lock(self, conversation_id: int) -> asyncio.Lock:
        return self._locks.setdefault(conversation_id, asyncio.Lock())

    async def stream_turn(self, conversation_id: int, message: str, *, user_id: str) -> AsyncIterator[GraphEvent]:
        async with self._lock(conversation_id):
            # New input always starts a fresh run from START, even after a failed or cancelled turn or over a
            # pending order picker (which is thereby abandoned); log_turn is the only node that writes the
            # history (this turn's user message lives in `turn_messages` until then), so an unfinished
            # turn leaves no history behind.
            graph_input = turn_input(conversation_id, user_id, message)
            async with aclosing(self._run(conversation_id, graph_input, user_id)) as events:
                async for event in events:
                    yield event

    async def pending_picker(self, conversation_id: int) -> dict | None:
        """The pending order-picker interrupt value, or None. A lock-free pre-check: resume_turn re-checks."""
        return picker_of(await self._graph.aget_state(thread_config(conversation_id)))

    async def resume_turn(
        self, conversation_id: int, order_id: str | None, *, user_id: str
    ) -> AsyncIterator[GraphEvent]:
        """Continue a turn paused at the order picker with the user's selection (spec 8.2).

        The paused run already carries user_id in its state and ownership of the conversation is checked by
        the API before this is called; user_id here only labels the resumed run's trace.
        """
        async with self._lock(conversation_id):
            # Re-read under the lock: a concurrent turn may have abandoned or resumed the picker since the
            # API's pre-check.
            picker = await self.pending_picker(conversation_id)
            if picker is None:
                raise NoPendingSelection
            if not is_offered(picker, order_id):
                raise OrderNotOffered
            resume = Command(resume={"order_id": order_id})
            async with aclosing(self._run(conversation_id, resume, user_id)) as events:
                async for event in events:
                    yield event

    async def _run(self, conversation_id: int, graph_input: Any, user_id: str) -> AsyncIterator[GraphEvent]:
        """Stream one graph run (call with the conversation lock held); ends with the picker card if it paused.

        The run sits inside its own Langfuse root span (a no-op when tracing is off); a run that finishes the
        turn stores the trace id in the checkpoint (`turn_trace_id`) so a later 👎 can score that trace.
        """
        config: dict[str, Any] = {
            "configurable": {"thread_id": str(conversation_id), "turn_started": time.monotonic()}
        }
        with self._tracing.turn(conversation_id, user_id) as span:
            stream = self._graph.astream(
                graph_input,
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
            # pick_order emits nothing (it re-runs on resume): the card comes from the checkpoint.
            snapshot = await self._graph.aget_state(thread_config(conversation_id))
            picker = picker_of(snapshot)
            values = snapshot.values
            trace_id = span.finish({key: values.get(key) for key in TRACE_METADATA}, values.get("intent") or None)
            if trace_id is not None and picker is None:
                await self._save_trace_id(conversation_id, trace_id)
        if picker is not None:
            yield OrderPicker(list(picker["orders"]), bool(picker["allow_policy_only"]), picker["reason"])
            yield Paused()
            return
        yield TurnDone(values.get("turn_message_id"), list(values.get("turn_pool_ids") or []))

    async def _save_trace_id(self, conversation_id: int, trace_id: str) -> None:
        """Best effort: a failed write only loses the 👎 score of this turn."""
        try:
            await self._graph.aupdate_state(
                thread_config(conversation_id), {"turn_trace_id": trace_id}, as_node="log_turn"
            )
        except Exception as exc:
            logger.warning("Saving the turn trace id failed with %s", type(exc).__name__)

    async def trace_for_message(self, conversation_id: int, message_id: int) -> str | None:
        """Best effort: the Langfuse trace id of the turn whose final assistant message has this DB id (same
        history walk as snapshot_for_message). None if tracing was off for that turn, absent, or on any error."""
        try:
            async for state in self._graph.aget_state_history(thread_config(conversation_id)):
                if state.values.get("turn_message_id") == message_id:
                    return state.values.get("turn_trace_id")
        except Exception as exc:
            logger.warning("Checkpoint history lookup failed with %s", type(exc).__name__)
        return None

    async def snapshot_for_message(self, conversation_id: int, message_id: int) -> dict | None:
        """Best effort: the retrieval snapshot of the turn whose final assistant message has this DB id, found in
        the checkpoint history (newest first; log_turn stamps `turn_message_id`). None if absent or on any error."""
        try:
            async for state in self._graph.aget_state_history(thread_config(conversation_id)):
                if state.values.get("turn_message_id") == message_id:
                    return state.values.get("retrieval_snapshot")
        except Exception as exc:
            logger.warning("Checkpoint history lookup failed with %s", type(exc).__name__)
        return None

    async def create_ticket(self, conversation_id: int, user_id: str) -> TicketOutcome:
        """Create the ticket the last turn offered; the offer is consumed on success (spec 8.4)."""
        async with self._lock(conversation_id):
            config = thread_config(conversation_id)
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
                ids = (await self._messages.append_turn(conversation_id, [reply])).messages
                # `messages` has the add_messages reducer: write only the new message, stamped with its DB id.
                await self._graph.aupdate_state(
                    config,
                    {
                        "messages": [reply.model_copy(update={"id": str(ids[0])})],
                        "human_options": [],
                        "ticket_draft": None,
                    },
                    as_node="log_turn",
                )
            except Exception as exc:
                # Class only: messages and exception text may hold user data.
                logger.error("Ticket %s created but recording it failed with %s", ticket_no, type(exc).__name__)
            return TicketOutcome(
                "created", ticket_no, payload["ticket_type"], existing=existing
            )

    async def create_refund_ticket(self, conversation_id: int, user_id: str, reason: str, note: str) -> TicketOutcome:
        """Create the refund ticket the last turn offered; the offer is consumed on success (spec 8.3).

        user_id is not needed: ownership of the conversation is checked by the API before this is called.
        """
        async with self._lock(conversation_id):
            config = thread_config(conversation_id)
            snapshot = await self._graph.aget_state(config)
            if snapshot.next:  # a turn that never finished: its offer is not in history
                return TicketOutcome("no_option")
            values = snapshot.values
            draft = values.get("refund_draft")
            if "refund" not in values.get("human_options", []) or draft is None:
                return TicketOutcome("no_option")
            order_id = draft["order_id"]
            repo = TicketRepository(self._session_factory)
            try:
                record = await repo.find_pending_refund(conversation_id, order_id)
                existing = record is not None
                if record is None:
                    description = f"Refund request for order {order_id}. Reason: {REFUND_REASONS[reason]}." + (
                        f" Note: {note}" if note else ""
                    )
                    record = await repo.create(
                        conversation_id, description, TicketType.after_sales, order_id=order_id, refund_reason=reason
                    )
            except TicketLimitError:
                return TicketOutcome("failed", error=LIMIT_MESSAGE)
            except (OperationalError, InterfaceError) as exc:
                logger.error("Refund ticket lookup or creation failed with %s", type(exc).__name__)
                return TicketOutcome("failed", error=UNAVAILABLE_MESSAGE)
            reply = AIMessage(
                f"Your open refund ticket {record.ticket_no} already covers order {order_id}."
                if existing
                else f"A refund ticket {record.ticket_no} has been submitted for order {order_id}."
            )
            # Same recovery rule as create_ticket: MySQL first, checkpoint after; a retry then finds the ticket.
            try:
                ids = (await self._messages.append_turn(conversation_id, [reply])).messages
                await self._graph.aupdate_state(
                    config,
                    {
                        "messages": [reply.model_copy(update={"id": str(ids[0])})],
                        "human_options": [],
                        "refund_draft": None,
                    },
                    as_node="log_turn",
                )
            except Exception as exc:
                # Class only: messages and exception text may hold user data.
                logger.error(
                    "Refund ticket %s created but recording it failed with %s", record.ticket_no, type(exc).__name__
                )
            return TicketOutcome("created", record.ticket_no, record.ticket_type.value, existing=existing)
