from dataclasses import dataclass

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.enums import ConversationStatus
from app.db.models import Conversation, Message

PREVIEW_CHARS = 40


@dataclass(frozen=True)
class Anchors:
    """Context anchors of one conversation; NULL columns read as 0 (nothing summarized / layer 1 from the start)."""

    summary: str | None
    summary_upto: int
    layer1_from: int


class ConversationRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def create(self, user_id: str) -> int:
        async with self._session_factory() as session:
            conversation = Conversation(user_id=user_id)
            session.add(conversation)
            await session.commit()
            return conversation.id

    async def get_owned(self, conversation_id: int, user_id: str) -> int | None:
        """Return the id only if the conversation exists and belongs to user_id."""
        async with self._session_factory() as session:
            stmt = select(Conversation.id).where(
                Conversation.id == conversation_id, Conversation.user_id == user_id
            )
            return (await session.execute(stmt)).scalar_one_or_none()

    async def get_status(self, conversation_id: int) -> ConversationStatus:
        async with self._session_factory() as session:
            stmt = select(Conversation.status).where(Conversation.id == conversation_id)
            return ConversationStatus.from_db((await session.execute(stmt)).scalar_one())

    async def get_anchors(self, conversation_id: int) -> Anchors:
        async with self._session_factory() as session:
            stmt = select(
                Conversation.summary, Conversation.summary_upto_msg_id, Conversation.layer1_from_msg_id
            ).where(Conversation.id == conversation_id)
            row = (await session.execute(stmt)).one()
            return Anchors(summary=row.summary, summary_upto=row.summary_upto_msg_id or 0, layer1_from=row.layer1_from_msg_id or 0)

    async def set_layer1_from(self, conversation_id: int, new_id: int) -> None:
        """Advance the layer-1 start anchor; a smaller or equal value is a no-op (the anchor only moves forward)."""
        async with self._session_factory() as session:
            await session.execute(
                update(Conversation)
                .where(
                    Conversation.id == conversation_id,
                    (Conversation.layer1_from_msg_id.is_(None)) | (Conversation.layer1_from_msg_id < new_id),
                )
                .values(layer1_from_msg_id=new_id)
            )
            await session.commit()

    async def list_for_user(self, user_id: str) -> list[dict]:
        """The user's conversations, most recently updated first, with a preview of the first user message."""
        first_user_message = (
            select(Message.content)
            .where(Message.conversation_id == Conversation.id, Message.role == "user")
            .order_by(Message.id)
            .limit(1)
            .correlate(Conversation)
            .scalar_subquery()
        )
        async with self._session_factory() as session:
            stmt = (
                select(Conversation, first_user_message.label("first_user"))
                .where(Conversation.user_id == user_id)
                .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
            )
            return [
                {
                    "conversation_id": conversation.id,
                    "created_at": conversation.created_at,
                    "updated_at": conversation.updated_at,
                    "preview": (first_user or "")[:PREVIEW_CHARS],
                    "summarized": conversation.summary_upto_msg_id is not None,
                }
                for conversation, first_user in (await session.execute(stmt)).all()
            ]
