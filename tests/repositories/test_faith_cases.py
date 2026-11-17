from datetime import datetime

from sqlalchemy import select, update

from app.db.models import FaithCase
from app.repositories.faith_cases import FaithCaseRepository

CITATIONS = [
    {"n": 1, "chunk_id": 7, "section_path": "Policy > Refunds", "question": "How long?", "answer": "5-7 days."},
    {"n": 2, "chunk_id": 9, "section_path": None, "question": "Which methods?", "answer": "Visa, PayPal."},
]


def _record(repo, **overrides):
    args = {
        "eval_id": "A43",
        "bucket": "A_policy",
        "query": "How long does a refund take?",
        "answer": "Your refund arrives on Friday [1].",
        "reason": "Promises a specific day.",
        "citations": CITATIONS,
        "judge_model": "deepseek-chat",
    }
    return repo.record_fabrication(**{**args, **overrides})


async def _row(session_factory, eval_id="A43") -> FaithCase:
    async with session_factory() as session:
        return (await session.execute(select(FaithCase).where(FaithCase.eval_id == eval_id))).scalar_one()


async def test_record_new_case(session_factory):
    await _record(FaithCaseRepository(session_factory))

    row = await _row(session_factory)
    assert (row.bucket, row.query, row.strategy, row.status) == (
        "A_policy",
        "How long does a refund take?",
        "hybrid_rerank",
        "未解决",
    )
    assert row.answer == "Your refund arrives on Friday [1]."
    assert row.reason == "Promises a specific day."
    assert row.judge_model == "deepseek-chat"
    assert row.seen_count == 1
    assert row.resolution is None and row.resolved_at is None


async def test_record_again_increments_and_updates(session_factory):
    repo = FaithCaseRepository(session_factory)
    await _record(repo)
    first = await _row(session_factory)

    await _record(repo, answer="New answer [2].", reason="New reason.", citations=CITATIONS[:1], judge_model="j2")

    async with session_factory() as session:
        rows = (await session.execute(select(FaithCase))).scalars().all()
    assert len(rows) == 1
    row = rows[0]
    assert row.seen_count == 2
    assert (row.answer, row.reason, row.judge_model) == ("New answer [2].", "New reason.", "j2")
    assert row.citations == CITATIONS[:1]
    assert row.status == "未解决"
    assert row.first_seen_at == first.first_seen_at
    assert row.last_seen_at >= first.last_seen_at


async def test_relapse_reopens_resolved(session_factory):
    repo = FaithCaseRepository(session_factory)
    await _record(repo)
    resolved_at = datetime(2026, 11, 1, 12, 0, 0)
    async with session_factory() as session:
        await session.execute(
            update(FaithCase)
            .where(FaithCase.eval_id == "A43")
            .values(status="已解决", resolution="Added the refund timing chunk.", resolved_at=resolved_at)
        )
        await session.commit()

    await _record(repo)

    row = await _row(session_factory)
    assert row.status == "未解决"
    assert row.resolution is None
    assert row.resolved_at == resolved_at
    assert row.seen_count == 2


async def test_relapse_reopens_no_action_needed(session_factory):
    repo = FaithCaseRepository(session_factory)
    await _record(repo)
    async with session_factory() as session:
        await session.execute(
            update(FaithCase).where(FaithCase.eval_id == "A43").values(status="无需解决", resolution="Judge error.")
        )
        await session.commit()

    await _record(repo)

    row = await _row(session_factory)
    assert (row.status, row.resolution) == ("未解决", None)


async def test_citations_json_roundtrip(session_factory):
    await _record(FaithCaseRepository(session_factory), eval_id="E07", bucket="E_multi")

    row = await _row(session_factory, "E07")
    assert row.citations == CITATIONS
    assert row.citations[1]["section_path"] is None
