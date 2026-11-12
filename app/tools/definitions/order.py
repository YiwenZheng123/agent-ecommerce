"""query_order tool."""

from typing import Annotated, Any

from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, Field, field_validator, model_validator

from app.tools.mock_data import (
    find_order_by_phone,
    get_order,
    mask_phone,
    normalize_phone,
    owns_order,
)

# "Does not exist" and "not yours" get the same reply; different replies would let a caller
# enumerate which order ids are real.
_NOT_FOUND = {"ok": True, "found": False, "message": "No matching order found."}


class QueryOrderArgs(BaseModel):
    order_id: str | None = Field(
        default=None, pattern=r"^\d{4,12}$", description="Order number, 4-12 digits."
    )
    phone: str | None = Field(
        default=None,
        pattern=r"^\+?\d{7,15}$",
        description="Phone number on the order. Spaces, dashes and a +86 prefix are accepted.",
    )
    context: Annotated[Any, InjectedToolArg]

    @field_validator("order_id", "phone", mode="before")
    @classmethod
    def _blank_is_none(cls, value: Any) -> Any:
        # Models often send "" for an omitted argument.
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("phone", mode="before")
    @classmethod
    def _normalize_phone(cls, value: Any) -> Any:
        return normalize_phone(value) if isinstance(value, str) else value

    @model_validator(mode="after")
    def _require_one_key(self):
        if not self.order_id and not self.phone:
            raise ValueError("Provide an order_id or a phone number.")
        return self


@tool(args_schema=QueryOrderArgs)
async def query_order(
    order_id: str | None = None, phone: str | None = None, context: Any = None
) -> dict:
    """Look up an order's status, items, total amount and creation time.

    Search by order_id, by the phone number on the order, or both (they must belong to the
    same order). Call this when the user asks about an order, its status or what it contains.
    Only the current customer's own orders are returned; the customer's identity is supplied
    by the system.
    """
    order = get_order(order_id) if order_id else find_order_by_phone(phone)
    if order is None or (phone and order.phone != phone) or not owns_order(order, context.user_id):
        return dict(_NOT_FOUND)
    return {
        "ok": True,
        "found": True,
        "order": {
            "order_id": order.order_id,
            "phone": mask_phone(order.phone),
            "status": order.status,
            "items": [
                {
                    "product_id": i.product_id,
                    "name": i.name,
                    "quantity": i.quantity,
                    "unit_price": i.unit_price,
                }
                for i in order.items
            ],
            "total_amount": order.total_amount,
            "created_at": order.created_at.isoformat(),
        },
    }
