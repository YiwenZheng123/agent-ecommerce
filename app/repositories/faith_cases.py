"""faith_cases ledger: one row per eval case the faithfulness judge caught fabricating (spec 9.4, DDL comments)."""

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import FaithCase

UNRESOLVED = "未解决"


class FaithCaseRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def _record_once(self, values: dict) -> None:
        async with self._session_factory() as session:
            row = (
                await session.execute(select(FaithCase).where(FaithCase.eval_id == values["eval_id"]))
            ).scalar_one_or_none()
            if row is None:
                session.add(FaithCase(**values))
            else:
                for key, value in values.items():
                    setattr(row, key, value)
                row.last_seen_at = func.now()
                row.seen_count = FaithCase.seen_count + 1
                # Caught again after being closed: a relapse. resolved_at stays to mark it as one.
                row.status = UNRESOLVED
                row.resolution = None
            await session.commit()

    async def record_fabrication(
        self,
        *,
        eval_id: str,
        bucket: str,
        query: str,
        answer: str,
        reason: str,
        citations: list[dict],
        judge_model: str | None,
        strategy: str = "hybrid_rerank",
    ) -> None:
        """Insert the case, or update it to this run's answer / reason / evidence and count one more sighting.

        Never marks a case resolved: a faithful verdict leaves the ledger alone (the caller simply does not call).
        """
        values = {
            "eval_id": eval_id,
            "bucket": bucket,
            "query": query,
            "strategy": strategy,
            "answer": answer,
            "reason": reason,
            "citations": citations,
            "judge_model": judge_model,
        }
        try:
            await self._record_once(values)
        except IntegrityError:
            # Another writer inserted the same eval_id between our select and insert: update it instead.
            await self._record_once(values)
