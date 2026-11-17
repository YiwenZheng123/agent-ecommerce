"""GraphRunner.create_ticket: the user-triggered ticket button (spec 8.4)."""

from sqlalchemy import select

from app.db.models import Conversation, Ticket
from app.graph.runner import TicketOutcome
from tests.graph.test_runner import (
    RecordingClassifier,
    make_runner,
    message_rows,
    new_conversation,
    run,
    saver,  # noqa: F401  (fixture)
    state_of,
)

COMPLAINT = "This is terrible, my parcel arrived broken"


async def tickets(session_factory) -> list[Ticket]:
    async with session_factory() as session:
        return list((await session.execute(select(Ticket).order_by(Ticket.created_at, Ticket.ticket_no))).scalars().all())


async def test_ticket_created_after_complaint(seeded_session_factory, saver):
    runner, _ = await make_runner(seeded_session_factory, saver, classifier=RecordingClassifier("complaint"))
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, COMPLAINT)
    outcome = await runner.create_ticket(cid, "u1")
    assert outcome.status == "created"
    assert outcome.existing is False and outcome.ticket_no
    rows = await tickets(seeded_session_factory)
    assert len(rows) == 1
    assert rows[0].ticket_type == "投诉" and rows[0].description == COMPLAINT
    expected = f"A support ticket {outcome.ticket_no} has been created for this conversation."
    state = await state_of(runner, cid)
    assert state["human_options"] == [] and state["ticket_draft"] is None
    assert state["messages"][-1].content == expected
    assert (await message_rows(seeded_session_factory))[-1] == ("assistant", expected)
    async with seeded_session_factory() as session:
        status = (await session.execute(select(Conversation.status).where(Conversation.id == cid))).scalar_one()
    assert status == "已转人工"  # ch02 side effect is kept


async def test_no_option_without_offer(seeded_session_factory, saver):
    runner, _ = await make_runner(seeded_session_factory, saver, classifier=RecordingClassifier("chitchat"))
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, "hi")
    assert (await runner.create_ticket(cid, "u1")).status == "no_option"
    assert await tickets(seeded_session_factory) == []


async def test_no_option_on_fresh_conversation(seeded_session_factory, saver):
    runner, _ = await make_runner(seeded_session_factory, saver)
    cid = await new_conversation(seeded_session_factory)
    assert (await runner.create_ticket(cid, "u1")).status == "no_option"


async def test_stale_option_after_next_turn(seeded_session_factory, saver):
    runner, _ = await make_runner(
        seeded_session_factory, saver, classifier=RecordingClassifier("complaint", "chitchat")
    )
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, COMPLAINT)
    await run(runner, cid, "hello")
    assert (await runner.create_ticket(cid, "u1")).status == "no_option"
    assert await tickets(seeded_session_factory) == []


async def test_click_after_success_is_no_option(seeded_session_factory, saver):
    runner, _ = await make_runner(seeded_session_factory, saver, classifier=RecordingClassifier("complaint"))
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, COMPLAINT)
    assert (await runner.create_ticket(cid, "u1")).status == "created"
    assert (await runner.create_ticket(cid, "u1")).status == "no_option"
    assert len(await tickets(seeded_session_factory)) == 1


async def test_second_complaint_ticket_returns_existing(seeded_session_factory, saver):
    runner, _ = await make_runner(seeded_session_factory, saver, classifier=RecordingClassifier("complaint"))
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, COMPLAINT)
    first = await runner.create_ticket(cid, "u1")
    await run(runner, cid, "Still terrible!")
    second = await runner.create_ticket(cid, "u1")
    assert second.status == "created" and second.existing is True
    assert second.ticket_no == first.ticket_no
    assert len(await tickets(seeded_session_factory)) == 1
    state = await state_of(runner, cid)
    assert state["messages"][-1].content == (
        f"A support ticket {first.ticket_no} has been created for this conversation."
    )


async def test_tool_failure_returns_failed_and_keeps_option(seeded_session_factory, saver):
    runner, _ = await make_runner(seeded_session_factory, saver, classifier=RecordingClassifier("complaint"))
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, COMPLAINT)

    async def boom(call, context):
        from app.tools.registry import ToolResult

        return ToolResult(call["id"], call["name"], False, '{"ok": false, "error": "Daily ticket limit reached."}')

    runner._registry.execute = boom
    outcome = await runner.create_ticket(cid, "u1")
    assert outcome == TicketOutcome("failed", error="Daily ticket limit reached.")
    assert (await state_of(runner, cid))["human_options"] == ["human", "ticket"]
