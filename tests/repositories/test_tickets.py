from datetime import date

import pytest
from sqlalchemy import select

from app.db.enums import ConversationStatus, TicketStatus, TicketType
from app.db.models import Ticket
from app.repositories.conversations import ConversationRepository
from app.repositories.tickets import TicketLimitError, TicketRepository

DAY = date(2026, 11, 11)


async def _setup(session_factory):
    conversation_id = await ConversationRepository(session_factory).create("alice")
    return conversation_id, TicketRepository(session_factory)


async def _insert_ticket(session_factory, conversation_id, ticket_no):
    async with session_factory() as session:
        session.add(
            Ticket(ticket_no=ticket_no, conversation_id=conversation_id, description="seed", ticket_type="售后")
        )
        await session.commit()


async def test_ticket_no_sequence(session_factory):
    conversation_id, repo = await _setup(session_factory)

    first = await repo.create(conversation_id, "Broken item", TicketType.after_sales, today=DAY)
    second = await repo.create(conversation_id, "Still broken", TicketType.complaint, today=DAY)

    assert first.ticket_no == "T20261111001"
    assert second.ticket_no == "T20261111002"
    assert first.ticket_type == TicketType.after_sales
    assert first.status == TicketStatus.pending
    assert await ConversationRepository(session_factory).get_status(conversation_id) == ConversationStatus.escalated


async def test_ticket_no_resets_per_day(session_factory):
    conversation_id, repo = await _setup(session_factory)
    await repo.create(conversation_id, "a", TicketType.inquiry, today=DAY)

    next_day = await repo.create(conversation_id, "b", TicketType.inquiry, today=date(2026, 11, 12))

    assert next_day.ticket_no == "T20261112001"


async def test_find_pending(session_factory):
    conversation_id, repo = await _setup(session_factory)
    assert await repo.find_pending(conversation_id, TicketType.complaint) is None

    created = await repo.create(conversation_id, "Rude agent", TicketType.complaint, today=DAY)

    assert await repo.find_pending(conversation_id, TicketType.complaint) == created
    assert await repo.find_pending(conversation_id, TicketType.inquiry) is None


async def test_ticket_limit(session_factory):
    conversation_id, repo = await _setup(session_factory)
    await _insert_ticket(session_factory, conversation_id, "T20261111999")

    with pytest.raises(TicketLimitError):
        await repo.create(conversation_id, "one too many", TicketType.inquiry, today=DAY)


async def test_retry_once_on_collision(session_factory, monkeypatch):
    conversation_id, repo = await _setup(session_factory)
    await _insert_ticket(session_factory, conversation_id, "T20261111001")

    original = repo._next_ticket_no
    calls = []

    async def flaky(session, day):
        calls.append(day)
        if len(calls) == 1:
            return "T20261111001"
        return await original(session, day)

    monkeypatch.setattr(repo, "_next_ticket_no", flaky)

    record = await repo.create(conversation_id, "collide", TicketType.after_sales, today=DAY)

    assert record.ticket_no == "T20261111002"
    assert len(calls) == 2
    async with session_factory() as session:
        count = len((await session.execute(select(Ticket))).scalars().all())
    assert count == 2
