from datetime import datetime
from typing import Annotated, Literal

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
    # Required but nullable: an explicit null means policy-only; a client that drops the field gets a 422.
    order_id: str | None = Field(pattern=r"^\d{4,12}$")


class ConversationItem(BaseModel):
    conversation_id: int
    created_at: datetime
    updated_at: datetime
    preview: str
    summarized: bool


class TranscriptMessage(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


class TicketRequest(BaseModel):
    user_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]


class FeedbackRequest(BaseModel):
    user_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    message_id: Annotated[int, Field(ge=1)]
    rating: Literal["up", "down"]


class FeedbackResponse(BaseModel):
    pooled: bool
    pool_id: int | None


class TicketResponse(BaseModel):
    ticket_no: str
    ticket_type: str
    existing: bool


REFUND_REASONS: dict[str, str] = {
    "changed_mind": "Changed my mind",
    "defective": "Defective or damaged",
    "wrong_item": "Wrong item or not as described",
    "missing_parts": "Missing parts",
    "late_delivery": "Arrived too late",
    "other": "Other",
}


class RefundTicketRequest(BaseModel):
    user_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    reason: Literal["changed_mind", "defective", "wrong_item", "missing_parts", "late_delivery", "other"]
    note: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] = ""


class RefundTicketResponse(BaseModel):
    ticket_no: str
    existing: bool
