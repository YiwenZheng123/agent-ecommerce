"""create_ticket tool."""

from typing import Annotated, Any, Literal

from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, Field

from app.db.enums import TicketType
from app.repositories.tickets import TicketLimitError, TicketRecord, TicketRepository

_LIMIT_MESSAGE = "Daily ticket limit reached. Please try again tomorrow."


class CreateTicketArgs(BaseModel):
    description: str = Field(
        min_length=1,
        max_length=1000,
        description="Summary of the user's issue, 1-1000 characters.",
    )
    ticket_type: Literal["after_sales", "complaint", "inquiry"] = Field(
        description="Ticket category."
    )
    context: Annotated[Any, InjectedToolArg]

    model_config = {"str_strip_whitespace": True}


def _payload(record: TicketRecord, existing: bool) -> dict:
    return {
        "ok": True,
        "ticket_no": record.ticket_no,
        "ticket_type": record.ticket_type.value,
        "status": record.status.value,
        "existing": existing,
    }


@tool(args_schema=CreateTicketArgs)
async def create_ticket(description: str, ticket_type: str, context: Any = None) -> dict:
    """Create a support ticket and hand the conversation over to a human agent.

    Only call this when the user explicitly asks for a human agent or asks to open a ticket.
    If a pending ticket of the same type already exists in this conversation, it is returned
    instead of creating a duplicate.
    """
    repo = TicketRepository(context.session_factory)
    kind = TicketType(ticket_type)
    existing = await repo.find_pending(context.conversation_id, kind)
    if existing is not None:
        return _payload(existing, True)
    try:
        record = await repo.create(context.conversation_id, description, kind)
    except TicketLimitError:
        return {"ok": False, "error": _LIMIT_MESSAGE}
    return _payload(record, False)
