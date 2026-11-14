import pytest

from app.knowledge.ingest import ingest_drafts
from app.knowledge.retriever import RetrievedChunk
from app.knowledge.types import ChunkDraft
from app.knowledge.vector_store import KnowledgeUnavailableError
from tests.knowledge.fakes import (
    DELIVERY_DRAFT_QUESTIONS,
    POSTAGE_ALIASES,
    FakeEmbedder,
    FakeVectorStore,
    make_fake_retriever,
    seed_kb,
)


async def seeded(session_factory, **kw):
    emb, store = FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES), FakeVectorStore()
    await seed_kb(session_factory, emb, store)
    return make_fake_retriever(session_factory, embedder=emb, store=store, **kw), emb, store


async def test_retriever_returns_semantic_match(session_factory):
    retriever, _, _ = await seeded(session_factory)
    chunks = await retriever.search("postage")
    assert chunks
    top = chunks[0]
    assert isinstance(top, RetrievedChunk)
    assert top.category == "delivery"
    assert top.questions == DELIVERY_DRAFT_QUESTIONS
    assert top.section_path == "Delivery" and top.content_type == "text" and top.is_key_clause is True
    scores = [c.score for c in chunks]
    assert scores == sorted(scores, reverse=True)
    assert all(s >= 0.2 for s in scores)


async def test_retriever_top_k_property_and_override(session_factory):
    retriever, _, _ = await seeded(session_factory, top_k=3, min_score=0.0)
    assert retriever.top_k == 3
    assert len(await retriever.search("shipping return payment", top_k=1)) == 1


async def test_retriever_min_score_filters(session_factory):
    retriever, emb, store = await seeded(session_factory)
    assert await retriever.search("postage", min_score=0.99) == []
    strict = make_fake_retriever(session_factory, embedder=emb, store=store, min_score=0.99)
    assert await strict.search("postage") == []


async def test_retriever_drops_ids_not_done_in_mysql(session_factory):
    retriever, emb, store = await seeded(session_factory, min_score=0.0)
    pending = await ingest_drafts(
        session_factory,
        [ChunkDraft("delivery", "postage postage", "pending answer", None, "text", False, "x#0:P")],
    )
    pending_id = pending.chunk_ids[0]
    query_vec = emb.encode(["postage"])[0]
    store.vectors[pending_id] = list(query_vec)  # perfect match, but the MySQL row is pending
    store.vectors[999_999] = list(query_vec)  # perfect match, but no MySQL row at all
    chunks = await retriever.search("postage")
    ids = [c.id for c in chunks]
    assert pending_id not in ids and 999_999 not in ids
    assert chunks and chunks[0].category == "delivery"


async def test_retriever_store_down_raises(session_factory):
    retriever, _, store = await seeded(session_factory)
    store.fail = True
    with pytest.raises(KnowledgeUnavailableError):
        await retriever.search("postage")
