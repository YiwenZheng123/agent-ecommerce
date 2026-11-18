"""Order summaries for the order picker: customer-safe fields only (no phone number)."""

from app.tools.mock_data import MockOrder, list_orders_for


def order_summary(order: MockOrder) -> dict:
    return {
        "order_id": order.order_id,
        "status": order.status,
        "created_at": order.created_at.isoformat(),
        "total_amount": order.total_amount,
        "items": [{"name": i.name, "quantity": i.quantity} for i in order.items],
    }


def picker_orders(user_id: str, limit: int = 10) -> list[dict]:
    return [order_summary(o) for o in list_orders_for(user_id)[:limit]]
