from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import LowConfidenceQuestion, Message


@dataclass(frozen=True)
class LowConfidenceRow:
    """One `low_confidence_questions` row, written with the turn that produced it."""

    raw_question: str
    source: str  # "retrieval_low_conf" | "self_check" | "user_feedback"
    reason: str


def _to_row(conversation_id: int, message: BaseMessage) -> Message:
    if isinstance(message, HumanMessage):
        return Message(conversation_id=conversation_id, role="user", content=message.content)
    if isinstance(message, AIMessage):
        tool_calls = [{"id": tc["id"], "name": tc["name"], "args": tc["args"]} for tc in message.tool_calls]
        return Message(
            conversation_id=conversation_id,
            role="assistant",
            content=message.content or None,
            tool_calls=tool_calls or None,
        )
    if isinstance(message, ToolMessage):
        return Message(
            conversation_id=conversation_id,
            role="tool",
            content=message.content,
            tool_call_id=message.tool_call_id,
        )
    raise TypeError(f"Unsupported message type: {type(message).__name__}")


def _from_row(row: Message) -> BaseMessage:
    if row.role == "user":
        return HumanMessage(content=row.content or "")
    if row.role == "assistant":
        tool_calls = [
            {"id": tc["id"], "name": tc["name"], "args": tc["args"], "type": "tool_call"}
            for tc in (row.tool_calls or [])
        ]
        return AIMessage(content=row.content or "", tool_calls=tool_calls)
    return ToolMessage(content=row.content or "", tool_call_id=row.tool_call_id or "")


class MessageRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def append_turn(
        self,
        conversation_id: int,
        messages: Sequence[BaseMessage],
        *,
        low_confidence: Sequence[LowConfidenceRow] = (),
    ) -> None:
        """Persist all messages of one turn, and its low-confidence pool rows, in a single transaction."""
        rows: list[Message | LowConfidenceQuestion] = [_to_row(conversation_id, m) for m in messages]
        rows += [
            LowConfidenceQuestion(
                conversation_id=conversation_id, raw_question=r.raw_question, source=r.source, reason=r.reason
            )
            for r in low_confidence
        ]
        async with self._session_factory() as session:
            session.add_all(rows)
            await session.commit()

    async def load_history(self, conversation_id: int) -> list[BaseMessage]:
        async with self._session_factory() as session:
            stmt = select(Message).where(Message.conversation_id == conversation_id).order_by(Message.id)
            return [_from_row(row) for row in (await session.execute(stmt)).scalars()]
