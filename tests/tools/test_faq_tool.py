import json

import pytest
from pydantic import ValidationError

from app.tools.definitions.faq import query_faq
from app.tools.registry import ToolContext


def make_ctx(factory, max_results=10) -> ToolContext:
    return ToolContext(conversation_id=1, session_factory=factory, max_results=max_results, user_id="u1")


async def test_faq_return_policy_hits(seeded_session_factory):
    res = await query_faq.ainvoke(
        {"keyword": " return ", "context": make_ctx(seeded_session_factory)}
    )
    assert res["ok"] is True
    assert res["items"]
    assert set(res["items"][0]) == {"question", "answer", "category"}
    assert res["truncated"] is False
    json.dumps(res)


async def test_faq_postage_misses(seeded_session_factory):
    res = await query_faq.ainvoke(
        {"keyword": "postage", "context": make_ctx(seeded_session_factory)}
    )
    assert res == {"ok": True, "items": [], "truncated": False, "message": "No FAQ matched."}


@pytest.mark.parametrize("keyword", ["邮费", "a b c d", ""])
async def test_faq_rejects_non_english_or_long(seeded_session_factory, keyword):
    with pytest.raises(ValidationError):
        await query_faq.ainvoke({"keyword": keyword, "context": make_ctx(seeded_session_factory)})


async def test_faq_truncation(seeded_session_factory):
    res = await query_faq.ainvoke(
        {"keyword": "order", "context": make_ctx(seeded_session_factory, max_results=1)}
    )
    assert len(res["items"]) == 1
    assert res["truncated"] is True
    assert res["hint"] == (
        "More than 1 results. Ask the user to narrow down "
        "(e.g. add a category or a more specific keyword)."
    )
