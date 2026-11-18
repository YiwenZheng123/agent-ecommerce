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
    assert state["messages"][-1].content == f"Your open support ticket {first.ticket_no} already covers this conversation."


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


async def test_next_turn_sees_ticket_message(seeded_session_factory, saver):
    from tests.fakes import ToolScriptedChatModel
    from tests.graph.test_runner import RecordingResolver, text

    classifier = RecordingClassifier("complaint", "order")
    resolver = RecordingResolver()
    model = ToolScriptedChatModel(responses=[text("Your order is on its way.")])
    runner, _ = await make_runner(
        seeded_session_factory, saver, classifier=classifier, resolver=resolver, model=model
    )
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, COMPLAINT)
    outcome = await runner.create_ticket(cid, "u1")
    expected = f"A support ticket {outcome.ticket_no} has been created for this conversation."
    await run(runner, cid, "Where is my order?")
    assert resolver.calls[-1][0] == "Where is my order?"
    assert {"role": "assistant", "text": expected} in resolver.calls[-1][1]
    assert expected in " ".join(str(m.content) for m in model.seen_inputs[0])
    assert expected in [m.content for m in (await state_of(runner, cid))["messages"]]


async def test_concurrent_double_click_creates_one_ticket(seeded_session_factory, saver):
    import asyncio

    runner, _ = await make_runner(seeded_session_factory, saver, classifier=RecordingClassifier("complaint"))
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, COMPLAINT)
    outcomes = await asyncio.gather(runner.create_ticket(cid, "u1"), runner.create_ticket(cid, "u1"))
    assert sorted(o.status for o in outcomes) == ["created", "no_option"]
    assert len(await tickets(seeded_session_factory)) == 1


async def test_history_write_failure_still_returns_created_and_retry_is_existing(seeded_session_factory, saver):
    from sqlalchemy.exc import OperationalError

    runner, _ = await make_runner(seeded_session_factory, saver, classifier=RecordingClassifier("complaint"))
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, COMPLAINT)
    real = runner._messages.append_turn

    async def failing(*args, **kwargs):
        raise OperationalError("insert", {}, Exception("down"))

    runner._messages.append_turn = failing
    first = await runner.create_ticket(cid, "u1")
    assert first.status == "created" and first.ticket_no and first.existing is False
    assert len(await tickets(seeded_session_factory)) == 1
    assert (await state_of(runner, cid))["human_options"] == ["human", "ticket"]  # aupdate_state did not run
    runner._messages.append_turn = real
    second = await runner.create_ticket(cid, "u1")
    assert second.status == "created" and second.existing is True
    assert second.ticket_no == first.ticket_no
    assert len(await tickets(seeded_session_factory)) == 1


async def test_unfinished_turn_offer_is_no_option(seeded_session_factory, saver):
    from sqlalchemy.exc import OperationalError

    runner, _ = await make_runner(seeded_session_factory, saver, classifier=RecordingClassifier("complaint"))
    cid = await new_conversation(seeded_session_factory)

    async def failing(*args, **kwargs):
        raise OperationalError("insert", {}, Exception("down"))

    runner._messages.append_turn = failing
    try:
        await run(runner, cid, COMPLAINT)
    except OperationalError:
        pass
    # the failed turn's checkpoint still holds the offer, but log_turn is pending
    assert (await state_of(runner, cid))["human_options"] == ["human", "ticket"]
    assert (await runner.create_ticket(cid, "u1")).status == "no_option"
    assert await tickets(seeded_session_factory) == []
