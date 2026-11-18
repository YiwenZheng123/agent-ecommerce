from app.graph.orders import order_summary, picker_orders
from app.tools.mock_data import get_order, list_orders_for


def test_list_orders_for_customer_a():
    orders = list_orders_for("customer-a")
    ids = {o.order_id for o in orders}

    assert ids == {str(n) for n in range(1001, 1011)} | {"1011", "1013", "1015", "1017", "1019"}
    assert "1012" not in ids
    created = [o.created_at for o in orders]
    assert created == sorted(created, reverse=True)


def test_list_orders_blank_user_is_empty():
    assert list_orders_for("  ") == []


def test_order_summary_has_no_phone():
    summary = order_summary(get_order("1003"))

    assert "phone" not in summary
    assert set(summary) == {"order_id", "status", "created_at", "total_amount", "items"}
    assert all(set(i) == {"name", "quantity"} for i in summary["items"])
    assert len(picker_orders("u1")) <= 10
