import json

import pytest

from app.db.enums import ConversationStatus
from app.repositories.conversations import ConversationRepository
from app.repositories.tickets import TicketLimitError, TicketRepository
from app.tools.definitions.ticket import create_ticket
from app.tools.registry import ToolContext


@pytest.fixture
async def ctx(session_factory) -> ToolContext:
    conversation_id = await ConversationRepository(session_factory).create("u1")
    return ToolContext(conversation_id=conversation_id, session_factory=session_factory, max_results=10, user_id="u1")


async def test_create_ticket_escalates(ctx, session_factory):
    res = await create_ticket.ainvoke(
        {"description": "  Wrong item received  ", "ticket_type": "after_sales", "context": ctx}
    )
    assert res["ok"] is True
    assert res["existing"] is False
    assert res["ticket_no"].startswith("T") and len(res["ticket_no"]) == 12
    assert res["ticket_type"] == "after_sales"
    assert res["status"] == "pending"
    json.dumps(res)
    status = await ConversationRepository(session_factory).get_status(ctx.conversation_id)
    assert status == ConversationStatus.escalated


async def test_create_ticket_dedupes(ctx):
    args = {"description": "Broken", "ticket_type": "complaint", "context": ctx}
    first = await create_ticket.ainvoke(args)
    second = await create_ticket.ainvoke(args)
    assert second["ticket_no"] == first["ticket_no"]
    assert second["existing"] is True


async def test_different_type_creates_new(ctx):
    first = await create_ticket.ainvoke(
        {"description": "Broken", "ticket_type": "complaint", "context": ctx}
    )
    second = await create_ticket.ainvoke(
        {"description": "Question", "ticket_type": "inquiry", "context": ctx}
    )
    assert second["ticket_no"] != first["ticket_no"]
    assert second["existing"] is False


async def test_ticket_limit_returns_error(ctx, monkeypatch):
    async def boom(self, *args, **kwargs):
        raise TicketLimitError("limit")

    monkeypatch.setattr(TicketRepository, "create", boom)
    res = await create_ticket.ainvoke(
        {"description": "Broken", "ticket_type": "complaint", "context": ctx}
    )
    assert res == {"ok": False, "error": "Daily ticket limit reached. Please try again tomorrow."}
