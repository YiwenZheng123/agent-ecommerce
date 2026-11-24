"""Flywheel: pooled low-confidence questions -> deduplicated review_queue gaps, in the background (spec 4)."""

import asyncio
import contextvars
import logging
from collections.abc import Iterable
from typing import NamedTuple

from app.flywheel.candidates import CandidateFinder
from app.flywheel.normalizer import Normalizer
from app.repositories.review import ReviewRepository

logger = logging.getLogger(__name__)


class BackfillResult(NamedTuple):
    processed: int  # rows merged into / opened in review_queue
    failed: int  # rows left unmatched (logged), retried by the next backfill


class Flywheel:
    def __init__(self, repo: ReviewRepository, finder: CandidateFinder, normalizer: Normalizer) -> None:
        self._repo = repo
        self._finder = finder
        self._normalizer = normalizer
        # One question at a time: dedup must see the row the previous question just created, and the finder's
        # vector cache is not safe to use concurrently.
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()

    async def process(self, pool_id: int) -> int | None:
        """Normalize + dedup one pool row into review_queue; the review id, or None when already matched / gone.

        Raises on failure (NormalizeError, DB errors) with nothing written: the row stays unmatched for backfill.
        """
        async with self._lock:
            row = await self._repo.pool_row(pool_id)
            if row is None or row.matched_review_id is not None:
                return None
            candidates = await self._finder.find(row.raw_question, await self._repo.all_candidates())
            result = await self._normalizer(row.raw_question, candidates)
            if result.matched_question_id is not None and result.matched_question_id not in {c.id for c in candidates}:
                result = result.model_copy(update={"matched_question_id": None})
            review_id = await self._repo.apply_match(pool_id, result)
            logger.info(
                "flywheel pool=%s review=%s matched=%s candidates=%s",
                pool_id,
                review_id,
                result.matched_question_id is not None,
                len(candidates),
            )
            return review_id

    def schedule(self, pool_ids: Iterable[int]) -> None:
        """Process each id in a background task; never blocks the caller's turn.

        Each task runs in an empty context: the caller's would carry LangGraph's `var_child_runnable_config` (the
        turn's Langfuse callback) and the turn's current OTel span, attaching the normalizer call to the turn's trace.
        """
        for pool_id in pool_ids:
            task = asyncio.create_task(self._run(pool_id), context=contextvars.Context())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _run(self, pool_id: int) -> None:
        try:
            await self.process(pool_id)
        except Exception as exc:
            # The type only: a message or traceback could carry the user's words.
            logger.warning("flywheel failed pool=%s (%s)", pool_id, type(exc).__name__)

    async def backfill(self) -> BackfillResult:
        """Process every unmatched pool row in order; failures are logged and skipped, and counted."""
        processed = failed = 0
        for pool_id in await self._repo.unmatched_pool_ids():
            try:
                if await self.process(pool_id) is not None:
                    processed += 1
            except Exception as exc:
                failed += 1
                logger.warning("flywheel failed pool=%s (%s)", pool_id, type(exc).__name__)
        return BackfillResult(processed, failed)

    async def shutdown(self) -> None:
        """Cancel in-flight tasks; their rows stay unmatched and the next backfill picks them up."""
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
