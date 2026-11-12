from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.enums import ConversationStatus
from app.db.models import Conversation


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
