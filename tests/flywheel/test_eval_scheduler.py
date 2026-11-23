import asyncio

from app.flywheel.eval_scheduler import EvalScheduler


async def test_scheduler_coalesces():
    runs, gate = [], asyncio.Event()

    async def run() -> None:
        runs.append(1)
        await gate.wait()

    scheduler = EvalScheduler(run)
    for _ in range(3):
        scheduler.request_retrieval_run()
    await asyncio.sleep(0)
    gate.set()
    for _ in range(20):
        await asyncio.sleep(0)
    assert len(runs) == 2


async def test_request_never_raises_and_run_failure_is_logged(caplog):
    async def boom() -> None:
        raise RuntimeError("user text here")

    scheduler = EvalScheduler(boom)
    scheduler.request_retrieval_run()
    for _ in range(5):
        await asyncio.sleep(0)
    assert "user text here" not in caplog.text
    assert "RuntimeError" in caplog.text
    scheduler.request_retrieval_run()  # still usable after a failed run


def test_request_without_event_loop_does_not_raise():
    async def noop() -> None: ...

    EvalScheduler(noop).request_retrieval_run()


async def test_shutdown_cancels_running_task():
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def slow() -> None:
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    scheduler = EvalScheduler(slow)
    scheduler.request_retrieval_run()
    await started.wait()
    await asyncio.wait_for(scheduler.shutdown(), 1)
    assert cancelled.is_set()

    # Designed behaviour: a request after shutdown starts a fresh run (the scheduler is not latched shut).
    started.clear()
    scheduler.request_retrieval_run()
    await asyncio.wait_for(started.wait(), 1)
    await asyncio.wait_for(scheduler.shutdown(), 1)
