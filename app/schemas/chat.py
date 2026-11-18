from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints


class ChatRequest(BaseModel):
    conversation_id: Annotated[int, Field(ge=1)] | None = None
    user_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    message: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
    ]


class ResumeRequest(BaseModel):
    conversation_id: Annotated[int, Field(ge=1)]
    user_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    # None: the user only asks about the policy, without picking an order.
    order_id: str | None = Field(default=None, pattern=r"^\d{4,12}$")


class TicketRequest(BaseModel):
    user_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]


class TicketResponse(BaseModel):
    ticket_no: str
    ticket_type: str
    existing: bool
