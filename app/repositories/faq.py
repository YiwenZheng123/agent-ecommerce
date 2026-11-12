from dataclasses import dataclass

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Faq


@dataclass(frozen=True)
class FaqItem:
    question: str
    answer: str
    category: str


class FaqRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def search(self, keyword: str, limit: int) -> list[FaqItem]:
        """Substring match on question or answer, ordered by id, at most `limit` rows."""
        stmt = (
            select(Faq)
            .where(
                or_(
                    Faq.question.contains(keyword, autoescape=True),
                    Faq.answer.contains(keyword, autoescape=True),
                )
            )
            .order_by(Faq.id)
            .limit(limit)
        )
        async with self._session_factory() as session:
            rows = (await session.execute(stmt)).scalars().all()
        return [FaqItem(question=r.question, answer=r.answer, category=r.category) for r in rows]
