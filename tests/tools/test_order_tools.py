import json

import pytest
from pydantic import ValidationError

from app.tools.definitions.logistics import query_logistics
from app.tools.definitions.order import query_order
from app.tools.mock_data import get_order
from app.tools.registry import ToolContext


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(conversation_id=1, session_factory=None, max_results=10, user_id="u1")  # type: ignore[arg-type]


async def test_order_and_phone_point_to_same_order(ctx):
    by_id = await query_order.ainvoke({"order_id": "1007", "context": ctx})
    by_phone = await query_order.ainvoke({"phone": "13800001007", "context": ctx})
    assert by_id["found"] is True
    assert by_id["order"] == by_phone["order"]
    both = await query_order.ainvoke(
        {"order_id": "1007", "phone": "13800001007", "context": ctx}
    )
    assert both["found"] is True
    mismatch = await query_order.ainvoke(
        {"order_id": "1007", "phone": "13800001008", "context": ctx}
    )
    assert mismatch == {"ok": True, "found": False, "message": "No matching order found."}


async def test_unknown_order_not_found(ctx):
    res = await query_order.ainvoke({"order_id": "9999", "context": ctx})
    assert res["found"] is False


async def test_phone_masked(ctx):
    res = await query_order.ainvoke({"order_id": "1007", "context": ctx})
    assert res["order"]["phone"] == "138****1007"
    assert "13800001007" not in json.dumps(res)


@pytest.mark.parametrize("phone", ["+86 138-0000-1007", "(138) 0000 1007", "8613800001007"])
async def test_phone_formats_normalized(ctx, phone):
    res = await query_order.ainvoke({"phone": phone, "context": ctx})
    assert res["found"] is True
    assert res["order"]["order_id"] == "1007"


async def test_query_order_requires_one_key(ctx):
    with pytest.raises(ValidationError, match="Provide an order_id or a phone number."):
        await query_order.ainvoke({"context": ctx})


async def test_query_order_rejects_bad_formats(ctx):
    with pytest.raises(ValidationError):
        await query_order.ainvoke({"order_id": "12", "context": ctx})
    with pytest.raises(ValidationError):
        await query_order.ainvoke({"phone": "abc", "context": ctx})


async def test_order_payload_shape(ctx):
    res = await query_order.ainvoke({"order_id": "1001", "context": ctx})
    order = res["order"]
    assert set(order) == {"order_id", "phone", "status", "items", "total_amount", "created_at"}
    assert set(order["items"][0]) == {"product_id", "name", "quantity", "unit_price"}
    json.dumps(res)


async def test_order_1001_in_transit_with_events(ctx):
    logi = await query_logistics.ainvoke({"order_id": "1001", "context": ctx})
    order = await query_order.ainvoke({"order_id": "1001", "context": ctx})
    assert logi["logistics"]["events"]
    assert logi["logistics"]["status"] == order["order"]["status"] == "in_transit"
    json.dumps(logi)


async def test_logistics_not_shipped(ctx):
    paid = next(str(n) for n in range(1001, 1021) if get_order(str(n)).status == "paid")
    res = await query_logistics.ainvoke({"order_id": paid, "context": ctx})
    assert res == {
        "ok": True,
        "found": True,
        "logistics": None,
        "message": "This order has not shipped yet.",
    }


async def test_logistics_unknown_order(ctx):
    res = await query_logistics.ainvoke({"order_id": "9999", "context": ctx})
    assert res == {"ok": True, "found": False, "message": "No matching order found."}


async def test_blank_order_id_falls_back_to_phone(ctx):
    res = await query_order.ainvoke({"order_id": "", "phone": "13800001001", "context": ctx})
    assert res["found"] is True
    assert res["order"]["order_id"] == "1001"


async def test_blank_phone_falls_back_to_order_id(ctx):
    res = await query_order.ainvoke({"order_id": "1001", "phone": "  ", "context": ctx})
    assert res["found"] is True
    assert res["order"]["order_id"] == "1001"


async def test_both_keys_blank_requires_one_key(ctx):
    with pytest.raises(ValidationError, match="Provide an order_id or a phone number."):
        await query_order.ainvoke({"order_id": "", "phone": "", "context": ctx})


NOT_FOUND = {"ok": True, "found": False, "message": "No matching order found."}


def as_user(user_id: str) -> ToolContext:
    return ToolContext(conversation_id=1, session_factory=None, max_results=10, user_id=user_id)  # type: ignore[arg-type]


async def test_others_order_looks_exactly_like_unknown(ctx):
    # Same reply for "not yours" and "does not exist", so order ids cannot be enumerated.
    unknown = await query_order.ainvoke({"order_id": "9999", "context": ctx})
    others = await query_order.ainvoke({"order_id": "1011", "context": ctx})
    assert others == unknown == NOT_FOUND


async def test_others_order_hidden_by_phone_too(ctx):
    res = await query_order.ainvoke({"phone": "13800001011", "context": ctx})
    assert res == NOT_FOUND


async def test_owner_sees_own_order_other_customer_does_not():
    mine = await query_order.ainvoke({"order_id": "1011", "context": as_user("customer-a")})
    theirs = await query_order.ainvoke({"order_id": "1011", "context": as_user("customer-b")})
    assert mine["found"] is True and mine["order"]["order_id"] == "1011"
    assert theirs == NOT_FOUND
    own_b = await query_order.ainvoke({"phone": "13800001012", "context": as_user("customer-b")})
    assert own_b["found"] is True


async def test_demo_orders_visible_to_any_user():
    for user in ("u1", "web-123", "customer-a"):
        res = await query_order.ainvoke({"order_id": "1001", "context": as_user(user)})
        assert res["found"] is True


@pytest.mark.parametrize("user_id", ["", "   "])
async def test_blank_user_owns_nothing(user_id):
    res = await query_order.ainvoke({"order_id": "1001", "context": as_user(user_id)})
    assert res == NOT_FOUND
    logi = await query_logistics.ainvoke({"order_id": "1001", "context": as_user(user_id)})
    assert logi == NOT_FOUND


async def test_logistics_of_others_order_looks_like_unknown(ctx):
    res = await query_logistics.ainvoke({"order_id": "1011", "context": ctx})
    assert res == NOT_FOUND
    mine = await query_logistics.ainvoke({"order_id": "1011", "context": as_user("customer-a")})
    assert mine["found"] is True
