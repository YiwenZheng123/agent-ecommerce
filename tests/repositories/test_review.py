from sqlalchemy import select

from app.db.models import LowConfidenceQuestion, ReviewQueue
from app.flywheel.normalizer import NormalizeResult
from app.repositories.messages import LowConfidenceRow, MessageRepository
from app.repositories.review import ReviewRepository


async def add_pool(session_factory, question: str, source: str = "user_feedback", chunks: dict | None = None) -> int:
    return await MessageRepository(session_factory).add_pool_row(
        None, LowConfidenceRow(question, source, "test reason", chunks)
    )


def new_gap(question: str = "What is the delivery fee?", answer: str = "(needs human answer)") -> NormalizeResult:
    return NormalizeResult(normalized_question=question, suggested_answer=answer, matched_question_id=None)


def match(review_id: int) -> NormalizeResult:
    return NormalizeResult(normalized_question="ignored", suggested_answer="ignored", matched_question_id=review_id)


async def review_row(session_factory, review_id: int) -> ReviewQueue:
    async with session_factory() as session:
        return await session.get(ReviewQueue, review_id)


async def pool(session_factory, pool_id: int) -> LowConfidenceQuestion:
    async with session_factory() as session:
        return await session.get(LowConfidenceQuestion, pool_id)


async def test_apply_match_new_gap_and_writes_back(session_factory):
    repo = ReviewRepository(session_factory)
    pid = await add_pool(session_factory, "how much is shipping??")
    rid = await repo.apply_match(pid, new_gap())
    row = await review_row(session_factory, rid)
    assert row.normalized_question == "What is the delivery fee?"
    assert row.ai_suggested_answer == "(needs human answer)"
    assert row.occurrence_count == 1 and row.review_status == "待审" and row.approved_answer is None
    assert (await pool(session_factory, pid)).matched_review_id == rid


async def test_apply_match_missing_target_is_new_gap(session_factory):
    repo = ReviewRepository(session_factory)
    pid = await add_pool(session_factory, "shipping cost")
    result = new_gap().model_copy(update={"matched_question_id": 999})
    rid = await repo.apply_match(pid, result)
    assert rid != 999
    assert (await review_row(session_factory, rid)).occurrence_count == 1
    assert (await pool(session_factory, pid)).matched_review_id == rid


async def test_apply_match_already_matched_changes_nothing(session_factory):
    repo = ReviewRepository(session_factory)
    pid = await add_pool(session_factory, "shipping cost")
    rid = await repo.apply_match(pid, new_gap())
    assert await repo.apply_match(pid, match(rid)) == rid
    assert (await review_row(session_factory, rid)).occurrence_count == 1


async def test_candidates_and_unmatched(session_factory):
    repo = ReviewRepository(session_factory)
    p1 = await add_pool(session_factory, "a")
    p2 = await add_pool(session_factory, "b")
    rid = await repo.apply_match(p1, new_gap())
    assert await repo.unmatched_pool_ids() == [p2]
    [c] = await repo.all_candidates()
    assert (c.id, c.question, c.status) == (rid, "What is the delivery fee?", "待审")
    assert (await repo.pool_row(p2)).raw_question == "b"
    assert await repo.pool_row(12345) is None


async def test_list_queue_by_occurrence_with_recurring(session_factory):
    repo = ReviewRepository(session_factory)
    low = await repo.apply_match(await add_pool(session_factory, "a"), new_gap("Q low"))
    high = await repo.apply_match(await add_pool(session_factory, "b"), new_gap("Q high"))
    await repo.apply_match(await add_pool(session_factory, "c"), match(high))
    rows = await repo.list_queue(None)
    assert [r["id"] for r in rows] == [high, low]
    assert rows[0]["occurrence_count"] == 2 and rows[0]["recurring"] is False
    assert await repo.set_status(low, "待审", "通过", "It is free.")
    assert [r["id"] for r in await repo.list_queue("通过")] == [low]
    assert [r["id"] for r in await repo.list_queue("待审")] == [high]
    await repo.apply_match(await add_pool(session_factory, "d"), match(low))
    reopened = [r for r in await repo.list_queue("待审") if r["id"] == low][0]
    assert reopened["recurring"] is True and reopened["approved_answer"] == "It is free."


async def test_detail_includes_originals(session_factory):
    repo = ReviewRepository(session_factory)
    p1 = await add_pool(session_factory, "shipping??", "retrieval_low_conf", {"items": [{"id": 1}]})
    p2 = await add_pool(session_factory, "delivery fee")
    rid = await repo.apply_match(p1, new_gap())
    await repo.apply_match(p2, match(rid))
    detail = await repo.detail(rid)
    assert detail["id"] == rid and detail["occurrence_count"] == 2 and detail["recurring"] is False
    assert [o["id"] for o in detail["originals"]] == [p1, p2]
    first = detail["originals"][0]
    assert first["raw_question"] == "shipping??" and first["source"] == "retrieval_low_conf"
    assert first["retrieved_chunks"] == {"items": [{"id": 1}]} and first["reason"] == "test reason"
    assert "created_at" in first
    assert await repo.detail(999) is None


async def test_set_status_is_conditional(session_factory):
    repo = ReviewRepository(session_factory)
    rid = await repo.apply_match(await add_pool(session_factory, "a"), new_gap())
    assert await repo.set_status(rid, "待审", "通过", "Answer.") is True
    assert await repo.set_status(rid, "待审", "通过", "Again.") is False
    assert await repo.set_status(rid, "待审", "驳回", None) is False
    row = await review_row(session_factory, rid)
    assert row.review_status == "通过" and row.approved_answer == "Answer."
    assert await repo.set_status(999, "待审", "驳回", None) is False


async def test_eval_runs_round_trip(session_factory):
    repo = ReviewRepository(session_factory)
    first = await repo.add_eval_run(10, {"recall_at_5": 0.8})
    second = await repo.add_eval_run(12, {"recall_at_5": 0.9})
    runs = await repo.eval_runs()
    assert [r["id"] for r in runs] == [first, second]
    assert runs[0]["triggered_by"] == "手动" and runs[0]["dataset_size"] == 10
    assert runs[1]["metrics"] == {"recall_at_5": 0.9} and "created_at" in runs[1]
    async with session_factory() as session:
        assert (await session.execute(select(ReviewQueue))).first() is None


async def test_set_status_can_rewrite_the_question(session_factory):
    repo = ReviewRepository(session_factory)
    rid = await repo.apply_match(await add_pool(session_factory, "a"), new_gap("old wording"))
    assert await repo.set_status(rid, "待审", "通过", "Answer.", normalized_question="new wording") is True
    row = await review_row(session_factory, rid)
    assert (row.review_status, row.normalized_question) == ("通过", "new wording")
