from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Conversation, ConversationSummary
from app.memory.tokens import count_text_tokens

SEGMENT_SEPARATOR = "\n"


def _project(contents: list[str], max_tokens: int) -> str:
    """Join segments (oldest first), dropping the oldest until the text fits; the newest segment is always kept."""
    kept = list(contents)
    while len(kept) > 1 and count_text_tokens(SEGMENT_SEPARATOR.join(kept)) > max_tokens:
        kept.pop(0)
    return SEGMENT_SEPARATOR.join(kept)


class SummaryRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def append_segment(
        self,
        conversation_id: int,
        *,
        from_msg_id: int,
        upto_msg_id: int,
        content: str,
        inject_segments: int,
        inject_max_tokens: int,
    ) -> int | None:
        """Append one summary segment and advance the conversation's anchor, all in one transaction.

        Returns the new seq, or None when the boundary is stale (another writer already covered upto_msg_id)
        or the seq collided; in both cases nothing is written.
        """
        async with self._session_factory() as session:
            try:
                advanced = await session.execute(
                    update(Conversation)
                    .where(
                        Conversation.id == conversation_id,
                        (Conversation.summary_upto_msg_id.is_(None)) | (Conversation.summary_upto_msg_id < upto_msg_id),
                    )
                    # updated_at set to itself: a background summary is not user activity, so neither the ORM
                    # onupdate nor MySQL's ON UPDATE CURRENT_TIMESTAMP may reorder the sidebar.
                    .values(summary_upto_msg_id=upto_msg_id, updated_at=Conversation.updated_at)
                )
                if advanced.rowcount == 0:
                    await session.rollback()
                    return None
                seq = (
                    await session.execute(
                        select(func.coalesce(func.max(ConversationSummary.seq), 0)).where(
                            ConversationSummary.conversation_id == conversation_id
                        )
                    )
                ).scalar_one() + 1
                session.add(
                    ConversationSummary(
                        conversation_id=conversation_id,
                        seq=seq,
                        from_msg_id=from_msg_id,
                        upto_msg_id=upto_msg_id,
                        content=content,
                    )
                )
                await session.flush()
                recent = await self._recent(session, conversation_id, inject_segments)
                await session.execute(
                    update(Conversation)
                    .where(Conversation.id == conversation_id)
                    .values(summary=_project(recent, inject_max_tokens), updated_at=Conversation.updated_at)
                )
                await session.commit()
                return seq
            except IntegrityError:
                await session.rollback()
                return None

    async def recent(self, conversation_id: int, n: int) -> list[str]:
        """The last n segment texts, oldest first."""
        async with self._session_factory() as session:
            return await self._recent(session, conversation_id, n)

    @staticmethod
    async def _recent(session: AsyncSession, conversation_id: int, n: int) -> list[str]:
        stmt = (
            select(ConversationSummary.content)
            .where(ConversationSummary.conversation_id == conversation_id)
            .order_by(ConversationSummary.seq.desc())
            .limit(n)
        )
        return list(reversed((await session.execute(stmt)).scalars().all()))
