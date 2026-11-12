"""query_logistics tool."""

from typing import Annotated, Any

from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, Field

from app.tools.mock_data import get_logistics, get_order, owns_order


class QueryLogisticsArgs(BaseModel):
    order_id: str = Field(pattern=r"^\d{4,12}$", description="Order number, 4-12 digits.")
    context: Annotated[Any, InjectedToolArg]


@tool(args_schema=QueryLogisticsArgs)
async def query_logistics(order_id: str, context: Any = None) -> dict:
    """Look up shipping status and tracking events for an order.

    Requires the order_id (if the user only gave a phone number, call query_order first).
    Call this when the user asks where a package is or when it will arrive.
    Only the current customer's own orders are returned.
    """
    # Same reply as an unknown order, so other customers' order ids cannot be probed.
    if not owns_order(get_order(order_id), context.user_id):
        return {"ok": True, "found": False, "message": "No matching order found."}
    logistics = get_logistics(order_id)
    if logistics is None:
        return {
            "ok": True,
            "found": True,
            "logistics": None,
            "message": "This order has not shipped yet.",
        }
    return {
        "ok": True,
        "found": True,
        "logistics": {
            "carrier": logistics.carrier,
            "tracking_no": logistics.tracking_no,
            "status": logistics.status,
            "events": [dict(e) for e in logistics.events],
        },
    }
