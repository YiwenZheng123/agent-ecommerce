from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Conversation, ConversationSummary
from app.memory.tokens import count_text_tokens

SEGMENT_SEPARATOR = "\n"
# Put between segment 1 and the newer segments when some in between were left out (M3 fix 2026-11-20); the resolve
# and agent prompts quote it verbatim.
SUMMARY_GAP_MARKER = "（中间部分梗概已省略）"

Segment = tuple[int, str]  # (seq, content)


def _join(first: Segment, rest: list[Segment]) -> str:
    parts = [first[1]]
    if rest and rest[0][0] != first[0] + 1:
        parts.append(SUMMARY_GAP_MARKER)
    parts.extend(content for _, content in rest)
    return SEGMENT_SEPARATOR.join(parts)


def _project(first: Segment, recent: list[Segment], max_tokens: int) -> str:
    """Segment 1 plus the newest segments (oldest first) that fit max_tokens, with the gap marker when segments in
    between are left out. Segment 1 and the newest segment are always kept (M3 user decision 2026-11-20: positional
    references like "the first order" must keep pointing at the real start of the conversation)."""
    rest = [s for s in recent if s[0] != first[0]]
    while len(rest) > 1 and count_text_tokens(_join(first, rest)) > max_tokens:
        rest.pop(0)
    return _join(first, rest)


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
                recent = await self._recent_rows(session, conversation_id, inject_segments)
                first = await self._first_row(session, conversation_id)
                await session.execute(
                    update(Conversation)
                    .where(Conversation.id == conversation_id)
                    .values(summary=_project(first, recent, inject_max_tokens), updated_at=Conversation.updated_at)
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

    @classmethod
    async def _recent(cls, session: AsyncSession, conversation_id: int, n: int) -> list[str]:
        return [content for _, content in await cls._recent_rows(session, conversation_id, n)]

    @staticmethod
    async def _recent_rows(session: AsyncSession, conversation_id: int, n: int) -> list[Segment]:
        """The last n segments as (seq, content), oldest first."""
        stmt = (
            select(ConversationSummary.seq, ConversationSummary.content)
            .where(ConversationSummary.conversation_id == conversation_id)
            .order_by(ConversationSummary.seq.desc())
            .limit(n)
        )
        return [(r.seq, r.content) for r in reversed((await session.execute(stmt)).all())]

    @staticmethod
    async def _first_row(session: AsyncSession, conversation_id: int) -> Segment:
        stmt = (
            select(ConversationSummary.seq, ConversationSummary.content)
            .where(ConversationSummary.conversation_id == conversation_id)
            .order_by(ConversationSummary.seq)
            .limit(1)
        )
        row = (await session.execute(stmt)).one()
        return row.seq, row.content
