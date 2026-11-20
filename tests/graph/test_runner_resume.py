"""GraphRunner over the order-picker interrupt: the picker card, resume_turn, and abandoning a pending picker
(spec 8.1, 8.2)."""

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from sqlalchemy import delete, func, select

from app.db.models import Message
from app.graph.orders import picker_orders
from app.graph.runner import NoPendingSelection, OrderNotOffered, OrderPicker, Options, Paused
from app.prompts.scripts import chitchat_reply
from app.services.chat_service import TextDelta
from tests.graph.helpers import kinds
from tests.fakes import ToolScriptedChatModel
from tests.graph.test_runner import (
    AGENT,
    SHOP,
    RecordingClassifier,
    RecordingResolver,
    joined,
    make_runner,
    new_conversation,
    saver,  # noqa: F401  (fixture)
    state_of,
    text,
)
from tests.knowledge.fakes import FakeEmbedder, FakeVectorStore, POSTAGE_ALIASES, make_fake_pipeline, seed_kb

NO_ORDER = "Can I return what I bought?"
REPLY = "Order 1003 can be returned within 30 days."


async def refund_runner(session_factory, saver, *, intents=("refund_return",), resolver=None):
    embedder = FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES)
    store = FakeVectorStore()
    await seed_kb(session_factory, embedder, store)
    pipeline = make_fake_pipeline(session_factory, embedder=embedder, store=store, min_rerank_score=0.0)
    runner, _ = await make_runner(
        session_factory,
        saver,
        classifier=RecordingClassifier(*intents),
        model=ToolScriptedChatModel(responses=[text(REPLY)]),
        pipeline=pipeline,
        resolver=resolver,
    )
    return runner


async def turn(runner, cid: int, message: str, user_id: str = "u1") -> list:
    return [e async for e in runner.stream_turn(cid, message, user_id=user_id)]


async def resume(runner, cid: int, order_id: str | None, user_id: str = "u1") -> list:
    return [e async for e in runner.resume_turn(cid, order_id, user_id=user_id)]


async def message_count(session_factory) -> int:
    async with session_factory() as session:
        return (await session.execute(select(func.count()).select_from(Message))).scalar_one()


async def snapshot_next(runner, cid: int) -> tuple[str, ...]:
    return (await runner._graph.aget_state({"configurable": {"thread_id": str(cid)}})).next


async def test_stream_turn_yields_picker_then_paused(seeded_session_factory, saver):
    runner = await refund_runner(seeded_session_factory, saver)
    cid = await new_conversation(seeded_session_factory)
    events = await turn(runner, cid, NO_ORDER)
    assert events[-2:] == [OrderPicker(picker_orders("u1"), True, "missing"), Paused()]
    assert not any(isinstance(e, Options) for e in events)
    assert await snapshot_next(runner, cid) == ("pick_order",)
    pending = await runner.pending_picker(cid)
    assert pending is not None and pending["orders"] == picker_orders("u1")
    assert await message_count(seeded_session_factory) == 0


async def test_resume_turn_completes_flow(seeded_session_factory, saver):
    runner = await refund_runner(seeded_session_factory, saver)
    cid = await new_conversation(seeded_session_factory)
    await turn(runner, cid, NO_ORDER)
    before = await message_count(seeded_session_factory)
    events = await resume(runner, cid, "1003")
    assert joined(events) == REPLY
    assert not any(isinstance(e, (OrderPicker, Paused)) for e in events)
    assert await snapshot_next(runner, cid) == ()
    assert await runner.pending_picker(cid) is None
    assert await message_count(seeded_session_factory) == before + 2
    state = await state_of(runner, cid)
    assert kinds(state["messages"]) == [(HumanMessage, NO_ORDER), (AIMessage, REPLY)]
    assert state["order_lookup"] == "found" and state["order"]["order_id"] == "1003"


async def test_resume_policy_only(seeded_session_factory, saver):
    runner = await refund_runner(seeded_session_factory, saver)
    cid = await new_conversation(seeded_session_factory)
    await turn(runner, cid, NO_ORDER)
    events = await resume(runner, cid, None)
    assert joined(events) == REPLY
    assert (await state_of(runner, cid))["order_lookup"] == "policy_only"


async def test_new_message_abandons_pending_picker(seeded_session_factory, saver):
    runner = await refund_runner(seeded_session_factory, saver, intents=("refund_return", "chitchat"))
    cid = await new_conversation(seeded_session_factory)
    await turn(runner, cid, NO_ORDER)
    events = await turn(runner, cid, "hi")
    assert events == [TextDelta(chitchat_reply(SHOP, AGENT))]
    assert await snapshot_next(runner, cid) == ()
    assert await runner.pending_picker(cid) is None
    state = await state_of(runner, cid)
    assert [(type(m), m.content) for m in state["messages"]] == [
        (HumanMessage, "hi"),
        (AIMessage, chitchat_reply(SHOP, AGENT)),
    ]
    assert all(m.id.isdigit() for m in state["messages"])
    assert NO_ORDER not in " ".join(str(m.content) for m in state["messages"])
    with pytest.raises(NoPendingSelection):
        await resume(runner, cid, "1003")


async def test_resume_without_pending_raises(seeded_session_factory, saver):
    runner = await refund_runner(seeded_session_factory, saver, intents=("chitchat",))
    cid = await new_conversation(seeded_session_factory)
    assert await runner.pending_picker(cid) is None
    with pytest.raises(NoPendingSelection):
        await resume(runner, cid, "1003")
    await turn(runner, cid, "hi")
    with pytest.raises(NoPendingSelection):
        await resume(runner, cid, None)


async def test_resume_rejects_order_not_offered(seeded_session_factory, saver):
    runner = await refund_runner(seeded_session_factory, saver)
    cid = await new_conversation(seeded_session_factory)
    await turn(runner, cid, NO_ORDER, user_id="customer-a")
    with pytest.raises(OrderNotOffered):
        await resume(runner, cid, "1012", user_id="customer-a")  # 1012 belongs to customer-b
    assert await snapshot_next(runner, cid) == ("pick_order",)
    assert await runner.pending_picker(cid) is not None
    assert await message_count(seeded_session_factory) == 0


async def test_concurrent_resumes_run_once(seeded_session_factory, saver):
    runner = await refund_runner(seeded_session_factory, saver)
    cid = await new_conversation(seeded_session_factory)
    await turn(runner, cid, NO_ORDER)
    results = await asyncio.wait_for(
        asyncio.gather(resume(runner, cid, "1003"), resume(runner, cid, "1003"), return_exceptions=True), timeout=10
    )
    assert sum(isinstance(r, NoPendingSelection) for r in results) == 1
    assert [joined(r) for r in results if isinstance(r, list)] == [REPLY]
    assert await message_count(seeded_session_factory) == 2


async def test_cancelled_resume_is_an_unfinished_turn(seeded_session_factory, saver):
    """Once resumed, pick_order is checkpointed: a cancelled resume ends like a cancelled ch05 turn."""
    runner = await refund_runner(seeded_session_factory, saver, intents=("refund_return", "chitchat"))
    cid = await new_conversation(seeded_session_factory)
    await turn(runner, cid, NO_ORDER)
    stream = runner.resume_turn(cid, "1003", user_id="u1")
    assert isinstance(await anext(stream), TextDelta)
    await stream.aclose()
    assert await runner.pending_picker(cid) is None
    assert await message_count(seeded_session_factory) == 0
    # The lock was released (this would hang otherwise) and the next message starts a fresh turn.
    events = await asyncio.wait_for(turn(runner, cid, "hi"), timeout=5)
    assert events == [TextDelta(chitchat_reply(SHOP, AGENT))]
    assert kinds((await state_of(runner, cid))["messages"]) == [
        (HumanMessage, "hi"),
        (AIMessage, chitchat_reply(SHOP, AGENT)),
    ]


async def test_history_window_comes_from_checkpoint(seeded_session_factory, tmp_path):
    """The second turn's resolver window is read from the checkpoint, even through a new runner."""
    path = str(tmp_path / "window.sqlite")
    cid = await new_conversation(seeded_session_factory)
    async with AsyncSqliteSaver.from_conn_string(path) as first_saver:
        runner, _ = await make_runner(
            seeded_session_factory, first_saver, model=ToolScriptedChatModel(responses=[text("First answer")])
        )
        await turn(runner, cid, "Where is order 1001?")
    async with seeded_session_factory() as session:  # MySQL history gone: only the checkpoint remembers
        await session.execute(delete(Message))
        await session.commit()
    resolver = RecordingResolver()
    async with AsyncSqliteSaver.from_conn_string(path) as second_saver:
        runner, _ = await make_runner(
            seeded_session_factory,
            second_saver,
            resolver=resolver,
            model=ToolScriptedChatModel(responses=[text("Second answer")]),
        )
        await turn(runner, cid, "And now?")
    assert resolver.calls == [
        (
            "And now?",
            [
                {"role": "user", "text": "Where is order 1001?"},
                {"role": "assistant", "text": "First answer"},
            ],
        )
    ]
