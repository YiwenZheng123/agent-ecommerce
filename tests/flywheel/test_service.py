import asyncio
import logging

from sqlalchemy import func, select

from app.db.models import LowConfidenceQuestion, ReviewQueue
from app.flywheel.candidates import Candidate, CandidateFinder
from app.flywheel.normalizer import NormalizeError, NormalizeResult
from app.flywheel.service import Flywheel
from app.repositories.messages import LowConfidenceRow, MessageRepository
from app.repositories.review import ReviewRepository
from tests.knowledge.fakes import FakeEmbedder

FEE = "What is the delivery fee?"


class FakeNormalizer:
    """Matches the first candidate when `match_first`, or returns a fixed id; records the candidates it saw."""

    def __init__(self, *, match_first: bool = True, fixed_id: int | None = None, fail: bool = False) -> None:
        self.match_first = match_first
        self.fixed_id = fixed_id
        self.fail = fail
        self.seen: list[list[Candidate]] = []

    async def __call__(self, text: str, candidates: list[Candidate]) -> NormalizeResult:
        self.seen.append(list(candidates))
        await asyncio.sleep(0)  # yield: without the service lock a concurrent process() would interleave here
        if self.fail:
            raise NormalizeError("TimeoutError")
        matched = self.fixed_id
        if matched is None and self.match_first and candidates:
            matched = candidates[0].id
        return NormalizeResult(normalized_question=FEE, suggested_answer="(needs human answer)", matched_question_id=matched)


def make_flywheel(session_factory, normalizer, top_k: int = 5) -> tuple[Flywheel, ReviewRepository]:
    repo = ReviewRepository(session_factory)
    return Flywheel(repo, CandidateFinder(FakeEmbedder(), top_k), normalizer), repo


async def add_pool(session_factory, question: str = "how much is shipping") -> int:
    return await MessageRepository(session_factory).add_pool_row(
        None, LowConfidenceRow(question, "user_feedback", "r", None)
    )


async def queue(session_factory) -> list[ReviewQueue]:
    async with session_factory() as session:
        return list((await session.execute(select(ReviewQueue).order_by(ReviewQueue.id))).scalars())


async def matched(session_factory, pool_id: int) -> int | None:
    async with session_factory() as session:
        return (await session.get(LowConfidenceQuestion, pool_id)).matched_review_id


async def seed_gap(session_factory, question: str, status: str = "待审", approved: str | None = None) -> int:
    async with session_factory() as session:
        row = ReviewQueue(normalized_question=question, review_status=status, approved_answer=approved)
        session.add(row)
        await session.commit()
        return row.id


async def test_process_creates_new_gap(session_factory):
    flywheel, _ = make_flywheel(session_factory, FakeNormalizer())
    pid = await add_pool(session_factory)
    rid = await flywheel.process(pid)
    [row] = await queue(session_factory)
    assert row.id == rid and row.normalized_question == FEE and row.occurrence_count == 1
    assert row.review_status == "待审" and row.ai_suggested_answer == "(needs human answer)"
    assert await matched(session_factory, pid) == rid
    assert await flywheel.process(pid) is None  # already matched: skipped


async def test_process_merges_pending(session_factory):
    flywheel, _ = make_flywheel(session_factory, FakeNormalizer())
    p1, p2 = await add_pool(session_factory), await add_pool(session_factory, "delivery fee?")
    r1 = await flywheel.process(p1)
    r2 = await flywheel.process(p2)
    [row] = await queue(session_factory)
    assert r1 == r2 == row.id and row.occurrence_count == 2 and row.review_status == "待审"
    assert await matched(session_factory, p1) == await matched(session_factory, p2) == row.id


async def test_process_rejected_stays_rejected(session_factory):
    rid = await seed_gap(session_factory, FEE, "驳回")
    flywheel, _ = make_flywheel(session_factory, FakeNormalizer())
    pid = await add_pool(session_factory)
    assert await flywheel.process(pid) == rid
    [row] = await queue(session_factory)
    assert row.occurrence_count == 2 and row.review_status == "驳回"


async def test_process_recurrence_reopens_approved(session_factory):
    rid = await seed_gap(session_factory, FEE, "通过", "Delivery is free over $50.")
    flywheel, repo = make_flywheel(session_factory, FakeNormalizer())
    pid = await add_pool(session_factory)
    assert await flywheel.process(pid) == rid
    [row] = await queue(session_factory)
    assert row.occurrence_count == 2 and row.review_status == "待审"
    assert row.approved_answer == "Delivery is free over $50."
    [listed] = await repo.list_queue("待审")
    assert listed["id"] == rid and listed["recurring"] is True


async def test_process_ignores_match_outside_candidates(session_factory):
    fee = await seed_gap(session_factory, FEE)
    password = await seed_gap(session_factory, "How do I reset my password?")
    # top_k=1: only the delivery-fee row is a candidate; the model names the password row anyway.
    normalizer = FakeNormalizer(fixed_id=password)
    flywheel, _ = make_flywheel(session_factory, normalizer, top_k=1)
    pid = await add_pool(session_factory, "what is the delivery fee")
    rid = await flywheel.process(pid)
    assert [c.id for c in normalizer.seen[0]] == [fee]
    assert rid not in (fee, password)
    rows = {r.id: r for r in await queue(session_factory)}
    assert len(rows) == 3 and rows[rid].occurrence_count == 1
    assert rows[fee].occurrence_count == 1 and rows[password].occurrence_count == 1
    assert await matched(session_factory, pid) == rid


async def test_process_failure_leaves_row_unmatched(session_factory, caplog):
    flywheel, _ = make_flywheel(session_factory, FakeNormalizer(fail=True))
    pid = await add_pool(session_factory, "secret user words")
    with caplog.at_level(logging.WARNING, logger="app.flywheel"):
        flywheel.schedule([pid])
        await asyncio.gather(*list(flywheel._tasks))
    assert await matched(session_factory, pid) is None
    assert await queue(session_factory) == []
    assert f"flywheel failed pool={pid} (NormalizeError)" in caplog.text
    assert "secret user words" not in caplog.text
    assert not flywheel._tasks


async def test_concurrent_same_question_merges(session_factory):
    flywheel, _ = make_flywheel(session_factory, FakeNormalizer())
    p1, p2 = await add_pool(session_factory), await add_pool(session_factory, "shipping fee how much")
    r1, r2 = await asyncio.gather(flywheel.process(p1), flywheel.process(p2))
    [row] = await queue(session_factory)
    assert r1 == r2 == row.id and row.occurrence_count == 2


async def test_backfill_processes_unmatched(session_factory):
    flywheel, repo = make_flywheel(session_factory, FakeNormalizer())
    p1 = await add_pool(session_factory)
    await flywheel.process(p1)
    p2, p3 = await add_pool(session_factory), await add_pool(session_factory, "fee?")
    assert await repo.unmatched_pool_ids() == [p2, p3]
    assert await flywheel.backfill() == (2, 0)
    assert await repo.unmatched_pool_ids() == []
    [row] = await queue(session_factory)
    assert row.occurrence_count == 3
    assert await flywheel.backfill() == (0, 0)


async def test_backfill_continues_after_failure(session_factory, caplog):
    normalizer = FakeNormalizer(fail=True)
    flywheel, repo = make_flywheel(session_factory, normalizer)
    p1, p2 = await add_pool(session_factory), await add_pool(session_factory)
    with caplog.at_level(logging.WARNING, logger="app.flywheel"):
        assert await flywheel.backfill() == (0, 2)
    assert f"flywheel failed pool={p2} (NormalizeError)" in caplog.text
    assert len(normalizer.seen) == 2
    assert await repo.unmatched_pool_ids() == [p1, p2]


async def test_schedule_runs_in_background_and_shutdown_cancels(session_factory):
    gate = asyncio.Event()

    async def slow(text, candidates):
        await gate.wait()
        return NormalizeResult(normalized_question=FEE, suggested_answer="x")

    flywheel, _ = make_flywheel(session_factory, slow)
    pid = await add_pool(session_factory)
    flywheel.schedule([pid])
    assert len(flywheel._tasks) == 1
    await asyncio.sleep(0.05)
    await flywheel.shutdown()
    assert not flywheel._tasks
    assert await matched(session_factory, pid) is None
    async with session_factory() as session:
        assert (await session.execute(select(func.count()).select_from(ReviewQueue))).scalar_one() == 0


async def test_schedule_runs_outside_the_callers_langchain_and_otel_context(session_factory):
    """The background run must not attach to the turn's trace: no inherited LangChain config (its Langfuse
    callback) and no current OTel span, or the flywheel's tokens are counted under the turn's intent."""
    from langchain_core.runnables.config import var_child_runnable_config
    from opentelemetry import trace
    from opentelemetry.trace import NonRecordingSpan, SpanContext

    seen: dict = {}

    async def spy(text, candidates):
        seen["config"] = var_child_runnable_config.get()
        seen["span"] = trace.get_current_span().get_span_context().is_valid
        return NormalizeResult(normalized_question=FEE, suggested_answer="x")

    flywheel, _ = make_flywheel(session_factory, spy)
    pid = await add_pool(session_factory)
    token = var_child_runnable_config.set({"callbacks": ["turn-handler"]})
    try:
        turn_span = NonRecordingSpan(SpanContext(trace_id=1, span_id=1, is_remote=False))
        with trace.use_span(turn_span):
            assert trace.get_current_span().get_span_context().is_valid  # the caller is inside the turn's span
            flywheel.schedule([pid])
    finally:
        var_child_runnable_config.reset(token)
    await asyncio.gather(*list(flywheel._tasks))
    assert seen == {"config": None, "span": False}
