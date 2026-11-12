import json

import pytest
from pydantic import ValidationError

from app.tools.definitions.product import query_product
from app.tools.registry import ToolContext


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(conversation_id=1, session_factory=None, max_results=10, user_id="u1")  # type: ignore[arg-type]


async def test_product_electronics_truncated(ctx):
    res = await query_product.ainvoke({"category": "electronics", "context": ctx})
    assert len(res["items"]) == 10
    assert res["truncated"] is True
    assert res["hint"] == (
        "More than 10 results. Ask the user to narrow down "
        "(e.g. add a category or a more specific keyword)."
    )
    assert set(res["items"][0]) == {
        "product_id", "name", "category", "price", "stock", "description",
    }
    json.dumps(res)


async def test_product_small_result(ctx):
    res = await query_product.ainvoke({"category": "books", "context": ctx})
    assert res["ok"] is True
    assert res["truncated"] is False
    assert "hint" not in res
    assert 4 <= len(res["items"]) <= 6


async def test_product_keyword_case_insensitive(ctx):
    first = await query_product.ainvoke({"category": "books", "context": ctx})
    word = first["items"][0]["name"].split()[0]
    lower = await query_product.ainvoke({"keyword": word.lower(), "context": ctx})
    upper = await query_product.ainvoke({"keyword": word.upper(), "context": ctx})
    assert lower["items"] and lower["items"] == upper["items"]


async def test_product_deterministic(ctx):
    a = await query_product.ainvoke({"category": "home", "context": ctx})
    b = await query_product.ainvoke({"category": "home", "context": ctx})
    assert a == b


async def test_product_requires_one(ctx):
    with pytest.raises(ValidationError, match="Provide a keyword or a category."):
        await query_product.ainvoke({"context": ctx})


async def test_product_bad_category(ctx):
    with pytest.raises(ValidationError):
        await query_product.ainvoke({"category": "toys", "context": ctx})
