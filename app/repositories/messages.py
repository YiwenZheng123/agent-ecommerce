from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Conversation, LowConfidenceQuestion, Message


@dataclass(frozen=True)
class LowConfidenceRow:
    """One `low_confidence_questions` row, written with the turn that produced it."""

    raw_question: str
    source: str  # "retrieval_low_conf" | "self_check" | "user_feedback"
    reason: str
    retrieved_chunks: dict | None = None  # snapshot of the recalled chunks; None when the entry point never retrieved


@dataclass(frozen=True)
class TurnIds:
    messages: dict[int, int]  # index in the turn's message list -> messages.id
    pool: list[int]  # low_confidence_questions.id, in the order the rows were passed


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


def _is_transcript(message: BaseMessage) -> bool:
    return isinstance(message, HumanMessage) or (isinstance(message, AIMessage) and not message.tool_calls)


# ch02-ch06 data still has assistant tool-call rows and role="tool" rows. The tool_calls filter is applied in Python
# because a JSON column can hold either SQL NULL or JSON null for "no calls", and the two need dialect-specific SQL.
_TRANSCRIPT = Message.role.in_(("user", "assistant"))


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
    ) -> TurnIds:
        """Persist the transcript part of one turn (user messages and final answers) plus its low-confidence rows.

        Tool-calling steps and tool results stay in the checkpoint only (ch07 spec 3.3). Returns
        the inserted ids: `messages` maps index in `messages` to db id, `pool` lists the low-confidence row ids. Touches conversations.updated_at.
        """
        indexed: list[tuple[int, Message]] = []
        step_texts: list[str] = []  # visible text of this turn's tool-calling steps, since the last user message
        for index, message in enumerate(messages):
            if not _is_transcript(message):
                if not isinstance(message, (AIMessage, ToolMessage)):
                    raise TypeError(f"Unsupported message type: {type(message).__name__}")
                if isinstance(message, AIMessage) and message.text.strip():
                    step_texts.append(message.text.strip())
                continue
            row = _to_row(conversation_id, message)
            if isinstance(message, HumanMessage):
                step_texts = []
            elif step_texts:
                # The user saw every step's text (the stream joins steps with "\n\n"); the final answer row keeps
                # all of it, not just the closing step.
                row.content = "\n\n".join([*step_texts, *([message.text.strip()] if message.text.strip() else [])])
                step_texts = []
            indexed.append((index, row))
        extras = [
            LowConfidenceQuestion(
                conversation_id=conversation_id, raw_question=r.raw_question,
                source=r.source,
                reason=r.reason,
                retrieved_chunks=r.retrieved_chunks,
            )
            for r in low_confidence
        ]
        async with self._session_factory() as session:
            session.add_all([row for _, row in indexed] + extras)
            await session.flush()
            await session.execute(
                update(Conversation).where(Conversation.id == conversation_id).values(updated_at=func.now())
            )
            ids = TurnIds({index: row.id for index, row in indexed}, [row.id for row in extras])
            await session.commit()
        return ids

    async def add_pool_row(self, conversation_id: int | None, row: LowConfidenceRow) -> int:
        """Write one pool row in its own transaction (feedback path, no turn around it); returns its id."""
        question = LowConfidenceQuestion(
            conversation_id=conversation_id,
            raw_question=row.raw_question,
            source=row.source,
            reason=row.reason,
            retrieved_chunks=row.retrieved_chunks,
        )
        async with self._session_factory() as session:
            session.add(question)
            await session.commit()
            return question.id

    async def find_turn_question(self, conversation_id: int, assistant_message_id: int) -> str | None:
        """Content of the closest user message before this assistant message (the question it answered)."""
        async with self._session_factory() as session:
            stmt = (
                select(Message.content)
                .where(
                    Message.conversation_id == conversation_id,
                    Message.role == "user",
                    Message.id < assistant_message_id,
                )
                .order_by(Message.id.desc())
                .limit(1)
            )
            return (await session.execute(stmt)).scalar_one_or_none()

    async def is_assistant_message(self, conversation_id: int, message_id: int) -> bool:
        """True if the message exists in this conversation with role "assistant"."""
        async with self._session_factory() as session:
            stmt = select(Message.id).where(
                Message.id == message_id, Message.conversation_id == conversation_id, Message.role == "assistant"
            )
            return (await session.execute(stmt)).first() is not None

    async def find_feedback_row(self, conversation_id: int, message_id: int) -> int | None:
        """Id of the pool row an earlier thumbs-down on this message wrote, if any."""
        async with self._session_factory() as session:
            stmt = (
                select(LowConfidenceQuestion.id)
                .where(
                    LowConfidenceQuestion.conversation_id == conversation_id,
                    LowConfidenceQuestion.source == "user_feedback",
                    LowConfidenceQuestion.reason == f"message_id={message_id}",
                )
                .order_by(LowConfidenceQuestion.id)
                .limit(1)
            )
            return (await session.execute(stmt)).scalar_one_or_none()

    async def load_range(self, conversation_id: int, after_id: int, upto_id: int) -> list[tuple[int, str, str]]:
        """Transcript rows with after_id < id <= upto_id as (id, role, content)."""
        async with self._session_factory() as session:
            stmt = (
                select(Message.id, Message.role, Message.content, Message.tool_calls)
                .where(Message.conversation_id == conversation_id, Message.id > after_id, Message.id <= upto_id, _TRANSCRIPT)
                .order_by(Message.id)
            )
            return [(r.id, r.role, r.content or "") for r in (await session.execute(stmt)).all() if not r.tool_calls]

    async def list_transcript(self, conversation_id: int) -> list[dict]:
        async with self._session_factory() as session:
            stmt = (
                select(Message.id, Message.role, Message.content, Message.created_at, Message.tool_calls)
                .where(Message.conversation_id == conversation_id, _TRANSCRIPT)
                .order_by(Message.id)
            )
            return [
                {"id": r.id, "role": r.role, "content": r.content or "", "created_at": r.created_at}
                for r in (await session.execute(stmt)).all()
                if not r.tool_calls
            ]

    async def load_history(self, conversation_id: int) -> list[BaseMessage]:
        async with self._session_factory() as session:
            stmt = select(Message).where(Message.conversation_id == conversation_id).order_by(Message.id)
            return [_from_row(row) for row in (await session.execute(stmt)).scalars()]
