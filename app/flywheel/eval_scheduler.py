"""Background retrieval-segment eval, requested after a review approval (spec 5): single-flight and coalescing.

A request while a run is in flight does not start a second concurrent run; it marks one follow-up run to start
when the current one ends, however many requests arrived meanwhile. Nothing here may disturb the approval that
asked for it, so the request never raises and a failed run only logs its exception type.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)


class EvalScheduler:
    def __init__(self, run: Callable[[], Awaitable[None]]) -> None:
        self._run = run
        self._task: asyncio.Task | None = None
        self._again = False

    def request_retrieval_run(self) -> None:
        try:
            if self._task is not None and not self._task.done():
                self._again = True
                return
            self._again = False
            loop = asyncio.get_running_loop()  # raises before a coroutine object exists when there is none
            self._task = loop.create_task(self._loop())  # the attribute keeps the reference alive
        except Exception as exc:  # e.g. no running event loop; the approval is already committed
            logger.warning("eval scheduler: could not start a retrieval run (%s)", type(exc).__name__)

    async def _loop(self) -> None:
        while True:
            try:
                await self._run()
            except Exception as exc:  # exception type only: the message may carry user text
                logger.warning("eval scheduler: retrieval run failed (%s)", type(exc).__name__)
            if not self._again:
                return
            self._again = False  # one follow-up run covers every request that arrived during the last one

    async def shutdown(self) -> None:
        task, self._task = self._task, None
        self._again = False
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
