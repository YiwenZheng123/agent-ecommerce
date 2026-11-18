from app.db.enums import TicketType
from app.repositories.conversations import ConversationRepository
from app.repositories.tickets import TicketRepository


async def _setup(session_factory):
    conversation_id = await ConversationRepository(session_factory).create("alice")
    return conversation_id, TicketRepository(session_factory)


async def test_refund_ticket_persists_order_and_reason(session_factory):
    cid, repo = await _setup(session_factory)

    created = await repo.create(cid, "Refund", TicketType.after_sales, order_id="1003", refund_reason="defective")
    found = await repo.find_pending_refund(cid, "1003")

    assert found is not None
    assert found.ticket_no == created.ticket_no
    assert (found.order_id, found.refund_reason) == ("1003", "defective")


async def test_find_pending_ignores_refund_tickets(session_factory):
    cid, repo = await _setup(session_factory)
    await repo.create(cid, "Refund", TicketType.after_sales, order_id="1003", refund_reason="defective")

    assert await repo.find_pending(cid, TicketType.after_sales) is None


async def test_find_pending_refund_is_per_order(session_factory):
    cid, repo = await _setup(session_factory)
    await repo.create(cid, "Refund", TicketType.after_sales, order_id="1003", refund_reason="defective")

    assert await repo.find_pending_refund(cid, "1005") is None
