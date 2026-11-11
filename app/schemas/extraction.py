from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints


class RequestType(str, Enum):
    refund_only = "refund_only"
    return_refund = "return_refund"
    exchange = "exchange"
    repair = "repair"
    reissue = "reissue"
    complaint = "complaint"
    other = "other"


class AfterSalesTicket(BaseModel):
    """Structured after-sales ticket extracted from a customer's message.

    Use only information explicitly stated by the customer. Never invent values.
    """

    order_id: str | None = Field(
        description=(
            "The order number copied exactly as written in the customer's text. "
            "null if not explicitly stated; never invent."
        ),
    )
    request_type: RequestType = Field(
        description=(
            "The kind of request. refund_only: money back without returning the item; "
            "return_refund: return the item and get a refund; "
            "exchange: swap for another size, color or item; "
            "repair: fix a defective or damaged item; "
            "reissue: resend a missing, lost or wrong item; "
            "complaint: complaint about service or experience with no concrete remedy asked; "
            "other: anything that does not fit the above."
        ),
    )
    expected_solution: str = Field(
        description=(
            "The solution the customer expects, summarized in one short English sentence."
        ),
    )
    reason: str | None = Field(
        description=(
            "The problem or reason given by the customer (e.g. damaged item, wrong size). "
            "null if not explicitly stated; never invent."
        ),
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description=(
            "Names of key fields the customer did not provide, e.g. [\"order_id\"]. "
            "Empty list if nothing is missing."
        ),
    )


class ExtractRequest(BaseModel):
    text: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
    ]
