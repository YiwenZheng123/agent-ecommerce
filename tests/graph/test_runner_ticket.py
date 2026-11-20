"""GraphRunner.create_ticket: the user-triggered ticket button (spec 8.4)."""

from sqlalchemy import select

from app.db.models import Conversation, Message, Ticket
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


async def test_ticket_reply_appends_once_with_db_id(seeded_session_factory, saver):
    runner, _ = await make_runner(seeded_session_factory, saver, classifier=RecordingClassifier("complaint"))
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, COMPLAINT)
    before = (await state_of(runner, cid))["messages"]
    outcome = await runner.create_ticket(cid, "u1")
    assert outcome.status == "created"
    after = (await state_of(runner, cid))["messages"]
    assert len(after) == len(before) + 1
    assert [m.id for m in after[:-1]] == [m.id for m in before]
    async with seeded_session_factory() as session:
        last_id = (await session.execute(select(Message.id).order_by(Message.id.desc()).limit(1))).scalar_one()
    assert after[-1].id == str(last_id)
    assert after[-1].content.startswith("A support ticket")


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


# --- create_refund_ticket: the refund button (spec 8.3) ---

REFUND_MESSAGE = "Can order 1003 be returned?"
REFUND_REPLY = "Here is my answer."
VERDICTS = {
    "eligible": '{"decision": "eligible", "reason": "Within 7 days."}',
    "not_eligible": '{"decision": "not_eligible", "reason": "Too late."}',
}


async def refund_ticket_runner(session_factory, saver, *verdicts: str):
    """A runner whose agent records one scripted refund verdict per turn (the last classifier intent repeats)."""
    from tests.fakes import ToolScriptedChatModel, tool_call_chunks
    from tests.graph.test_runner import text
    from tests.knowledge.fakes import FakeEmbedder, FakeVectorStore, POSTAGE_ALIASES, make_fake_pipeline, seed_kb

    embedder = FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES)
    store = FakeVectorStore()
    await seed_kb(session_factory, embedder, store)
    pipeline = make_fake_pipeline(session_factory, embedder=embedder, store=store, min_rerank_score=0.0)
    responses = []
    for verdict in verdicts:
        responses += [tool_call_chunks("c1", "record_refund_verdict", VERDICTS[verdict]), text(REFUND_REPLY)]
    runner, _ = await make_runner(
        session_factory,
        saver,
        classifier=RecordingClassifier("refund_return"),
        model=ToolScriptedChatModel(responses=responses),
        pipeline=pipeline,
    )
    return runner


async def test_refund_ticket_created_with_columns(seeded_session_factory, saver):
    runner = await refund_ticket_runner(seeded_session_factory, saver, "eligible")
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, REFUND_MESSAGE)
    assert (await state_of(runner, cid))["human_options"] == ["refund"]
    outcome = await runner.create_refund_ticket(cid, "u1", "defective", "Cracked screen")
    assert outcome.status == "created" and outcome.existing is False and outcome.ticket_no
    rows = await tickets(seeded_session_factory)
    assert len(rows) == 1
    assert rows[0].order_id == "1003" and rows[0].refund_reason == "defective" and rows[0].ticket_type == "售后"
    assert rows[0].description == "Refund request for order 1003. Reason: Defective or damaged. Note: Cracked screen"
    expected = f"A refund ticket {outcome.ticket_no} has been submitted for order 1003."
    state = await state_of(runner, cid)
    assert state["human_options"] == [] and state["refund_draft"] is None
    assert state["messages"][-1].content == expected
    assert (await message_rows(seeded_session_factory))[-1] == ("assistant", expected)


async def test_refund_ticket_description_without_note(seeded_session_factory, saver):
    runner = await refund_ticket_runner(seeded_session_factory, saver, "eligible")
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, REFUND_MESSAGE)
    await runner.create_refund_ticket(cid, "u1", "other", "")
    assert (await tickets(seeded_session_factory))[0].description == "Refund request for order 1003. Reason: Other."


async def test_refund_ticket_no_option_when_not_eligible_or_consumed(seeded_session_factory, saver):
    runner = await refund_ticket_runner(seeded_session_factory, saver, "not_eligible", "eligible")
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, REFUND_MESSAGE)
    assert (await runner.create_refund_ticket(cid, "u1", "defective", "")).status == "no_option"
    await run(runner, cid, REFUND_MESSAGE)
    assert (await runner.create_refund_ticket(cid, "u1", "defective", "")).status == "created"
    assert (await runner.create_refund_ticket(cid, "u1", "defective", "")).status == "no_option"
    assert len(await tickets(seeded_session_factory)) == 1


async def test_second_refund_offer_for_same_order_is_existing(seeded_session_factory, saver):
    runner = await refund_ticket_runner(seeded_session_factory, saver, "eligible", "eligible")
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, REFUND_MESSAGE)
    first = await runner.create_refund_ticket(cid, "u1", "defective", "")
    await run(runner, cid, REFUND_MESSAGE)
    second = await runner.create_refund_ticket(cid, "u1", "missing_parts", "")
    assert second.status == "created" and second.existing is True and second.ticket_no == first.ticket_no
    assert len(await tickets(seeded_session_factory)) == 1
    expected = f"Your open refund ticket {first.ticket_no} already covers order 1003."
    assert (await state_of(runner, cid))["messages"][-1].content == expected
    assert (await message_rows(seeded_session_factory))[-1] == ("assistant", expected)


async def test_plain_ticket_not_swallowed_by_refund_ticket(seeded_session_factory, saver):
    runner = await refund_ticket_runner(seeded_session_factory, saver, "eligible", "not_eligible")
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, REFUND_MESSAGE)
    refund = await runner.create_refund_ticket(cid, "u1", "defective", "")
    await run(runner, cid, REFUND_MESSAGE)
    plain = await runner.create_ticket(cid, "u1")
    assert plain.status == "created" and plain.existing is False and plain.ticket_no != refund.ticket_no
    assert len(await tickets(seeded_session_factory)) == 2


async def test_refund_ticket_limit_is_failed_and_keeps_option(seeded_session_factory, saver, monkeypatch):
    from app.repositories.tickets import TicketLimitError, TicketRepository

    async def full(*args, **kwargs):
        raise TicketLimitError("full")

    runner = await refund_ticket_runner(seeded_session_factory, saver, "eligible")
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, REFUND_MESSAGE)
    monkeypatch.setattr(TicketRepository, "create", full)
    outcome = await runner.create_refund_ticket(cid, "u1", "defective", "")
    assert outcome == TicketOutcome("failed", error="Daily ticket limit reached. Please try again tomorrow.")
    assert (await state_of(runner, cid))["human_options"] == ["refund"]


async def test_refund_ticket_no_option_on_fresh_conversation(seeded_session_factory, saver):
    runner, _ = await make_runner(seeded_session_factory, saver)
    cid = await new_conversation(seeded_session_factory)
    assert (await runner.create_refund_ticket(cid, "u1", "other", "")).status == "no_option"


async def test_refund_ticket_blank_note_adds_no_suffix(seeded_session_factory, saver):
    from app.schemas.chat import RefundTicketRequest

    note = RefundTicketRequest(user_id="u1", reason="other", note="   ").note
    runner = await refund_ticket_runner(seeded_session_factory, saver, "eligible")
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, REFUND_MESSAGE)
    await runner.create_refund_ticket(cid, "u1", "other", note)
    assert (await tickets(seeded_session_factory))[0].description == "Refund request for order 1003. Reason: Other."
