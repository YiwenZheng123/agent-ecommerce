import pytest
from sqlalchemy import select

from app.db.models import KnowledgeChunk
from app.knowledge import vectorize as vec_mod
from app.knowledge.ingest import ingest_drafts
from app.knowledge.types import ChunkDraft, vector_text
from app.knowledge.vectorize import kb_status, vectorize_pending
from tests.knowledge.fakes import FakeEmbedder, FakeVectorStore


def make(i, key=False):
    return ChunkDraft("returns", f"question {i}", f"answer {i}", "Sec", "text", key, f"doc#0:Sec{i}")


async def seed(session_factory, n):
    await ingest_drafts(session_factory, [make(i, key=(i == 0)) for i in range(n)])


async def rows(session_factory):
    async with session_factory() as s:
        return (await s.execute(select(KnowledgeChunk).order_by(KnowledgeChunk.id))).scalars().all()


async def test_vectorize_marks_done_and_upserts(session_factory):
    await seed(session_factory, 3)
    store, emb = FakeVectorStore(), FakeEmbedder()
    res = await vectorize_pending(session_factory, emb, store)
    assert (res.processed, res.remaining) == (3, 0)
    rs = await rows(session_factory)
    assert all(r.vectorize_status == "done" and r.vector_id == str(r.id) for r in rs)
    assert set(store.vectors) == {r.id for r in rs}


async def test_vector_text_used(session_factory):
    await seed(session_factory, 2)
    emb = FakeEmbedder()
    await vectorize_pending(session_factory, emb, FakeVectorStore())
    assert emb.calls == [[vector_text("returns", f"question {i}", f"answer {i}") for i in range(2)]]


async def test_limit_stops_early(session_factory):
    await seed(session_factory, 10)
    res = await vectorize_pending(session_factory, FakeEmbedder(), FakeVectorStore(), batch_size=3, limit=4)
    assert (res.processed, res.remaining) == (4, 6)


async def test_rerun_picks_up_remaining(session_factory):
    await seed(session_factory, 10)
    store, emb = FakeVectorStore(), FakeEmbedder()
    await vectorize_pending(session_factory, emb, store, limit=4)
    res = await vectorize_pending(session_factory, emb, store)
    assert (res.processed, res.remaining) == (6, 0)
    assert store.count() == 10


async def test_crash_after_upsert_before_mark_done_reruns_cleanly(session_factory, monkeypatch):
    await seed(session_factory, 10)
    store, emb = FakeVectorStore(), FakeEmbedder()
    real = vec_mod._mark_done
    state = {"n": 0}

    async def flaky(sf, ids):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("crash")
        await real(sf, ids)

    monkeypatch.setattr(vec_mod, "_mark_done", flaky)
    with pytest.raises(RuntimeError):
        await vectorize_pending(session_factory, emb, store, batch_size=4)
    assert all(r.vectorize_status == "pending" for r in await rows(session_factory))
    assert store.count() == 4
    res = await vectorize_pending(session_factory, emb, store, batch_size=4)
    assert res.remaining == 0
    st = await kb_status(session_factory, store)
    assert st.done == 10 == store.count() and st.consistent


async def test_upsert_failure_leaves_pending(session_factory):
    await seed(session_factory, 3)
    from app.knowledge.vector_store import KnowledgeUnavailableError

    with pytest.raises(KnowledgeUnavailableError):
        await vectorize_pending(session_factory, FakeEmbedder(), FakeVectorStore(fail_on_upsert_call=1))
    assert all(r.vectorize_status == "pending" for r in await rows(session_factory))


async def test_status_consistent(session_factory):
    await seed(session_factory, 3)
    store = FakeVectorStore()
    st = await kb_status(session_factory, store)
    assert (st.total, st.pending, st.done, st.key_clauses) == (3, 3, 0, 1)
    assert st.milvus_count == 0 and not st.consistent
    await vectorize_pending(session_factory, FakeEmbedder(), store)
    st = await kb_status(session_factory, store)
    assert (st.pending, st.done, st.milvus_count, st.consistent) == (0, 3, 3, True)


async def test_status_when_store_down(session_factory):
    await seed(session_factory, 2)
    store = FakeVectorStore()
    store.fail = True
    st = await kb_status(session_factory, store)
    assert st.milvus_count is None and st.consistent is False and st.total == 2


async def test_vectorize_writes_text_and_category(session_factory):
    drafts = [
        ChunkDraft("specs", "Does the K8 support Mac?", "Yes.", "Sec", "spec", False, "doc#0:a", "electronics"),
        ChunkDraft("returns", "Can I return it?", "Within 30 days.", "Sec", None, False, "doc#0:b"),
    ]
    await ingest_drafts(session_factory, drafts)
    store = FakeVectorStore()
    await vectorize_pending(session_factory, FakeEmbedder(), store)
    by_text = {r.text: r for r in store.rows.values()}
    k8 = by_text[vector_text("specs", "Does the K8 support Mac?", "Yes.")]
    assert (k8.product_category, k8.content_type) == ("electronics", "spec")
    ret = by_text[vector_text("returns", "Can I return it?", "Within 30 days.")]
    assert (ret.product_category, ret.content_type) == ("general", "")
