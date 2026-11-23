"""review_queue + eval_runs access for the ch09 flywheel and its review page (spec 4)."""

from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import EvalRun, LowConfidenceQuestion, ReviewQueue
from app.flywheel.candidates import Candidate
from app.flywheel.normalizer import NormalizeResult

PENDING, APPROVED, REJECTED = "待审", "通过", "驳回"
MANUAL = "手动"


def _queue_dict(row: ReviewQueue) -> dict[str, Any]:
    return {
        "id": row.id,
        "normalized_question": row.normalized_question,
        "ai_suggested_answer": row.ai_suggested_answer,
        "occurrence_count": row.occurrence_count,
        "review_status": row.review_status,
        "approved_answer": row.approved_answer,
        # A recurrence: approved once, then caught again by an entry point and sent back to review (spec 4).
        "recurring": row.review_status == PENDING and row.approved_answer is not None,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


def _original_dict(row: LowConfidenceQuestion) -> dict[str, Any]:
    return {
        "id": row.id,
        "raw_question": row.raw_question,
        "source": row.source,
        "reason": row.reason,
        "created_at": row.created_at,
        "retrieved_chunks": row.retrieved_chunks,
    }


class ReviewRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def all_candidates(self) -> list[Candidate]:
        """Every review_queue row, whatever its status: dedup checks pending and already-reviewed gaps alike."""
        async with self._session_factory() as session:
            rows = await session.execute(
                select(ReviewQueue.id, ReviewQueue.normalized_question, ReviewQueue.review_status).order_by(
                    ReviewQueue.id
                )
            )
            return [Candidate(id=r.id, question=r.normalized_question, status=r.review_status) for r in rows]

    async def pool_row(self, pool_id: int) -> LowConfidenceQuestion | None:
        async with self._session_factory() as session:
            return await session.get(LowConfidenceQuestion, pool_id)

    async def unmatched_pool_ids(self) -> list[int]:
        async with self._session_factory() as session:
            rows = await session.execute(
                select(LowConfidenceQuestion.id)
                .where(LowConfidenceQuestion.matched_review_id.is_(None))
                .order_by(LowConfidenceQuestion.id)
            )
            return list(rows.scalars())

    async def apply_match(self, pool_id: int, result: NormalizeResult) -> int:
        """One transaction: count the pool row into the matched gap (or a new one) and write the link back.

        Matched 待审 / 驳回: count + 1, status kept. Matched 通过: count + 1 and back to 待审 with approved_answer
        kept (a recurrence). No match, or the matched row no longer exists: a new 待审 row. A pool row that is
        already linked (e.g. a backfill racing the server) is left alone and its existing review id returned.
        """
        async with self._session_factory() as session, session.begin():
            pool = (
                await session.execute(
                    select(LowConfidenceQuestion).where(LowConfidenceQuestion.id == pool_id).with_for_update()
                )
            ).scalar_one()
            if pool.matched_review_id is not None:
                return pool.matched_review_id
            target = None
            if result.matched_question_id is not None:
                target = (
                    await session.execute(
                        select(ReviewQueue).where(ReviewQueue.id == result.matched_question_id).with_for_update()
                    )
                ).scalar_one_or_none()
            if target is None:
                target = ReviewQueue(
                    normalized_question=result.normalized_question,
                    ai_suggested_answer=result.suggested_answer,
                    occurrence_count=1,
                    review_status=PENDING,
                )
                session.add(target)
                await session.flush()
            else:
                target.occurrence_count = ReviewQueue.occurrence_count + 1
                if target.review_status == APPROVED:
                    target.review_status = PENDING
            pool.matched_review_id = target.id
            return target.id

    async def list_queue(self, status: str | None) -> list[dict[str, Any]]:
        stmt = select(ReviewQueue).order_by(ReviewQueue.occurrence_count.desc(), ReviewQueue.id)
        if status is not None:
            stmt = stmt.where(ReviewQueue.review_status == status)
        async with self._session_factory() as session:
            return [_queue_dict(r) for r in (await session.execute(stmt)).scalars()]

    async def detail(self, review_id: int) -> dict[str, Any] | None:
        """The row plus every pool row merged into it (oldest first)."""
        async with self._session_factory() as session:
            row = await session.get(ReviewQueue, review_id)
            if row is None:
                return None
            originals = await session.execute(
                select(LowConfidenceQuestion)
                .where(LowConfidenceQuestion.matched_review_id == review_id)
                .order_by(LowConfidenceQuestion.id)
            )
            return {**_queue_dict(row), "originals": [_original_dict(o) for o in originals.scalars()]}

    async def set_status(
        self,
        review_id: int,
        expect: str,
        new: str,
        approved_answer: str | None,
        *,
        normalized_question: str | None = None,
    ) -> bool:
        """Conditional update: False when the row is missing or no longer in `expect` (double click, stale page).

        `approved_answer=None` leaves the stored answer as it is (a rejected recurrence keeps its last approval);
        `normalized_question` (the reviewer's rewrite) replaces the question in the same update.
        """
        values: dict[str, Any] = {"review_status": new}
        if approved_answer is not None:
            values["approved_answer"] = approved_answer
        if normalized_question is not None:
            values["normalized_question"] = normalized_question
        async with self._session_factory() as session, session.begin():
            result = await session.execute(
                update(ReviewQueue)
                .where(ReviewQueue.id == review_id, ReviewQueue.review_status == expect)
                .values(**values)
            )
            return result.rowcount == 1

    async def add_eval_run(self, dataset_size: int, metrics: dict[str, Any]) -> int:
        run = EvalRun(triggered_by=MANUAL, dataset_size=dataset_size, metrics=metrics)
        async with self._session_factory() as session, session.begin():
            session.add(run)
            await session.flush()
            return run.id

    async def eval_runs(self) -> list[dict[str, Any]]:
        async with self._session_factory() as session:
            rows = await session.execute(select(EvalRun).order_by(EvalRun.created_at, EvalRun.id))
            return [
                {
                    "id": r.id,
                    "triggered_by": r.triggered_by,
                    "dataset_size": r.dataset_size,
                    "metrics": r.metrics,
                    "created_at": r.created_at,
                }
                for r in rows.scalars()
            ]
