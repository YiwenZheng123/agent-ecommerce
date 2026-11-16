import pytest
from sqlalchemy import func, select

from app.db.models import KnowledgeChunk
from app.knowledge import ingest as ingest_mod
from app.knowledge.ingest import ingest_drafts
from app.knowledge.types import ChunkDraft


def make(q, a, group="doc#0:Sec"):
    return ChunkDraft("returns", q, a, "Sec", "text", False, group)


async def all_rows(session_factory):
    async with session_factory() as s:
        return (await s.execute(select(KnowledgeChunk).order_by(KnowledgeChunk.id))).scalars().all()


async def test_ingest_inserts_pending(session_factory):
    res = await ingest_drafts(session_factory, [make("q1", "a1"), make("q2", "a2")])
    assert res.inserted == 2 and res.duplicates == 0 and len(res.chunk_ids) == 2
    rows = await all_rows(session_factory)
    assert [r.vectorize_status for r in rows] == ["pending", "pending"]


async def test_ingest_skips_existing_fingerprint(session_factory):
    drafts = [make("q1", "a1"), make("q2", "a2")]
    await ingest_drafts(session_factory, drafts)
    res = await ingest_drafts(session_factory, drafts)
    assert res.inserted == 0 and res.duplicates == 2 and res.chunk_ids == []


async def test_ingest_dedupes_within_batch(session_factory):
    res = await ingest_drafts(session_factory, [make("q1", "a1"), make("Q1 ", "a1")])
    assert res.inserted == 1 and res.duplicates == 1
    assert len(await all_rows(session_factory)) == 1


async def test_ingest_links_pointers_within_group_only(session_factory):
    drafts = [
        make("q1", "a1", "g1"), make("q2", "a2", "g1"),
        make("q3", "a3", "g2"), make("q4", "a4", "g2"),
    ]
    await ingest_drafts(session_factory, drafts)
    r = await all_rows(session_factory)
    assert (r[0].prev_chunk_id, r[0].next_chunk_id) == (None, r[1].id)
    assert (r[1].prev_chunk_id, r[1].next_chunk_id) == (r[0].id, None)
    assert (r[2].prev_chunk_id, r[2].next_chunk_id) == (None, r[3].id)
    assert (r[3].prev_chunk_id, r[3].next_chunk_id) == (r[2].id, None)


async def test_ingest_rolls_back_on_error(session_factory, monkeypatch):
    async def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(ingest_mod, "link_pointers", boom)
    with pytest.raises(RuntimeError):
        await ingest_drafts(session_factory, [make("q1", "a1"), make("q2", "a2")])
    async with session_factory() as s:
        assert (await s.execute(select(func.count()).select_from(KnowledgeChunk))).scalar_one() == 0


async def test_second_ingest_adds_only_new_chunk(session_factory):
    await ingest_drafts(session_factory, [make("q1", "a1"), make("q2", "a2")])
    res = await ingest_drafts(session_factory, [make("q1", "a1"), make("q2", "a2 changed")])
    assert res.inserted == 1 and res.duplicates == 1


async def test_ingest_writes_product_category(session_factory):
    drafts = [
        ChunkDraft("returns", "q1", "a1", "Sec", "text", False, "doc#0:Sec", "beauty"),
        make("q2", "a2"),
    ]
    await ingest_drafts(session_factory, drafts)
    rows = await all_rows(session_factory)
    assert [r.product_category for r in rows] == ["beauty", "general"]
