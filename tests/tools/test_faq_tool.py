import json

import pytest
from pydantic import ValidationError

from app.tools.definitions.faq import query_faq
from app.tools.registry import ToolContext, ToolRegistry
from tests.knowledge.fakes import (
    POSTAGE_ALIASES,
    FakeEmbedder,
    FakeVectorStore,
    make_fake_retriever,
    seed_kb,
)

EMPTY = {"ok": True, "items": [], "truncated": False, "message": "No FAQ matched."}


def make_ctx(factory, knowledge, max_results=10) -> ToolContext:
    return ToolContext(
        conversation_id=1,
        session_factory=factory,
        max_results=max_results,
        user_id="u1",
        knowledge=knowledge,
    )


async def seeded_retriever(session_factory, **kw):
    emb, store = FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES), FakeVectorStore()
    await seed_kb(session_factory, emb, store)
    return make_fake_retriever(session_factory, embedder=emb, store=store, **kw), store


async def test_faq_postage_now_hits(session_factory):
    retriever, _ = await seeded_retriever(session_factory)
    res = await query_faq.ainvoke({"keyword": " postage ", "context": make_ctx(session_factory, retriever)})
    assert res["ok"] is True
    assert res["items"][0]["question"] == "How much does shipping cost?"
    assert res["items"][0]["category"] == "delivery"


async def test_faq_items_shape_unchanged(session_factory):
    retriever, _ = await seeded_retriever(session_factory, min_score=0.0)
    res = await query_faq.ainvoke(
        {"keyword": "shipping return payment", "context": make_ctx(session_factory, retriever)}
    )
    assert res["items"]
    assert all(set(item) == {"question", "answer", "category"} for item in res["items"])
    assert res["truncated"] is False
    assert "hint" not in res
    json.dumps(res)


async def test_faq_no_match_message(session_factory):
    retriever = make_fake_retriever(session_factory)  # empty store and empty table
    res = await query_faq.ainvoke({"keyword": "postage", "context": make_ctx(session_factory, retriever)})
    assert res == EMPTY


@pytest.mark.parametrize("keyword", ["邮费", "a b c d", ""])
async def test_faq_rejects_non_english_or_long(session_factory, keyword):
    retriever = make_fake_retriever(session_factory)
    with pytest.raises(ValidationError):
        await query_faq.ainvoke({"keyword": keyword, "context": make_ctx(session_factory, retriever)})


async def test_faq_respects_max_results(session_factory):
    retriever, _ = await seeded_retriever(session_factory, min_score=0.0)
    res = await query_faq.ainvoke(
        {
            "keyword": "shipping return payment",
            "context": make_ctx(session_factory, retriever, max_results=1),
        }
    )
    assert len(res["items"]) == 1
    assert res["truncated"] is False


async def test_faq_store_down_returns_unavailable(session_factory):
    retriever, store = await seeded_retriever(session_factory)
    store.fail = True
    reg = ToolRegistry(timeout_seconds=2, max_retries=1, backoff_seconds=0)
    reg.register(query_faq)
    result = await reg.execute(
        {"name": "query_faq", "args": {"keyword": "postage"}, "id": "c1", "type": "tool_call"},
        make_ctx(session_factory, retriever),
    )
    assert result.ok is False
    assert json.loads(result.content) == {
        "ok": False,
        "error": "The lookup service is temporarily unavailable.",
    }
