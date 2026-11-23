from datetime import datetime

import pytest
from sqlalchemy import update
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from sqlalchemy import select

from app.db.models import LowConfidenceQuestion, Message
from app.memory import tokens
from app.memory.trimming import trim_history
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import LowConfidenceRow, MessageRepository


def _tool_turn(n: int):
    return [
        HumanMessage(content=f"Where is my order {n}?"),
        AIMessage(
            content="",
            tool_calls=[{"id": f"c{n}", "name": "lookup_order", "args": {"order_id": n}, "type": "tool_call"}],
        ),
        ToolMessage(content='{"status": "shipped"}', tool_call_id=f"c{n}"),
        AIMessage(content=f"Order {n} has shipped."),
    ]


async def test_append_and_load_round_trip(session_factory):
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = MessageRepository(session_factory)
    await repo.append_turn(conversation_id, _tool_turn(1))

    history = await repo.load_history(conversation_id)

    # Ch07 section 3.3: only the user message and the final answer are persisted.
    assert [type(m) for m in history] == [HumanMessage, AIMessage]
    assert history[0].content == "Where is my order 1?"
    assert history[1].content == "Order 1 has shipped."

    async with session_factory() as session:
        rows = (await session.execute(select(Message).order_by(Message.id))).scalars().all()
    assert [r.role for r in rows] == ["user", "assistant"]
    assert all(r.tool_calls is None for r in rows)


async def test_append_rejects_unsupported_message_type(session_factory):
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = MessageRepository(session_factory)

    with pytest.raises(TypeError):
        await repo.append_turn(conversation_id, [HumanMessage(content="hi"), SystemMessage(content="x")])

    assert await repo.load_history(conversation_id) == []


async def test_trimmed_history_starts_with_human(session_factory, monkeypatch):
    # Pin the divisor so the budget below does not depend on the calibrated default: at 1.5 chars/token,
    # 130 tokens keeps some but not all of the three tool turns (the trim has to cut mid-history).
    monkeypatch.setattr(tokens, "_chars_per_token", 1.5)
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = MessageRepository(session_factory)
    for n in (1, 2, 3):
        await repo.append_turn(conversation_id, _tool_turn(n))

    trimmed = trim_history(await repo.load_history(conversation_id), budget=130)

    assert trimmed
    assert isinstance(trimmed[0], HumanMessage)
    call_ids = {tc["id"] for m in trimmed if isinstance(m, AIMessage) for tc in m.tool_calls}
    for m in trimmed:
        if isinstance(m, ToolMessage):
            assert m.tool_call_id in call_ids


async def test_append_turn_skips_tool_steps_and_returns_ids(session_factory):
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = MessageRepository(session_factory)

    ids = (await repo.append_turn(conversation_id, _tool_turn(1))).messages

    assert set(ids) == {0, 3}
    assert ids[0] < ids[3]
    async with session_factory() as session:
        rows = (await session.execute(select(Message).order_by(Message.id))).scalars().all()
    assert [(r.id, r.role) for r in rows] == [(ids[0], "user"), (ids[3], "assistant")]


async def test_final_answer_row_keeps_text_written_on_tool_call_steps(session_factory):
    # The agent often writes its reply on the step that calls offer_human_options and closes with a short line;
    # the user saw all of it (steps joined by the stream's "\n\n" separator), so the stored final answer holds all of it.
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = MessageRepository(session_factory)
    turn = [
        HumanMessage(content="改一下订单 1009 的地址"),
        AIMessage(content="I'll look up your order first.", tool_calls=[{"id": "a", "name": "query_order", "args": {}, "type": "tool_call"}]),
        ToolMessage(content='{"ok": true}', tool_call_id="a"),
        AIMessage(content="", tool_calls=[{"id": "b", "name": "query_logistics", "args": {}, "type": "tool_call"}]),
        ToolMessage(content='{"ok": true}', tool_call_id="b"),
        AIMessage(content="Sorry, the address cannot be changed.", tool_calls=[{"id": "c", "name": "offer_human_options", "args": {}, "type": "tool_call"}]),
        ToolMessage(content='{"ok": true}', tool_call_id="c"),
        AIMessage(content="You can choose an option below."),
        HumanMessage(content="next"),
        AIMessage(content="Plain answer."),
    ]

    ids = (await repo.append_turn(conversation_id, turn)).messages

    assert set(ids) == {0, 7, 8, 9}
    rows = await repo.load_range(conversation_id, 0, ids[9])
    assert [(role, content) for _, role, content in rows] == [
        ("user", "改一下订单 1009 的地址"),
        ("assistant", "I'll look up your order first.\n\nSorry, the address cannot be changed.\n\nYou can choose an option below."),
        ("user", "next"),
        ("assistant", "Plain answer."),
    ]


async def test_load_range_bounds_and_filters_legacy_tool_rows(session_factory):
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = MessageRepository(session_factory)
    first = (await repo.append_turn(conversation_id, [HumanMessage(content="q1"), AIMessage(content="a1")])).messages
    async with session_factory() as session:  # legacy rows written by ch02-ch06
        session.add_all(
            [
                Message(conversation_id=conversation_id, role="assistant", content=None, tool_calls=[{"id": "c", "name": "t", "args": {}}]),
                Message(conversation_id=conversation_id, role="tool", content="{}", tool_call_id="c"),
            ]
        )
        await session.commit()
    second = (await repo.append_turn(conversation_id, [HumanMessage(content="q2"), AIMessage(content="a2")])).messages

    rows = await repo.load_range(conversation_id, first[0], second[1])

    assert rows == [(first[1], "assistant", "a1"), (second[0], "user", "q2"), (second[1], "assistant", "a2")]
    assert await repo.load_range(conversation_id, 0, first[0]) == [(first[0], "user", "q1")]
    assert await repo.load_range(conversation_id, second[1], second[1]) == []

    transcript = await repo.list_transcript(conversation_id)
    assert [(t["role"], t["content"]) for t in transcript] == [
        ("user", "q1"), ("assistant", "a1"), ("user", "q2"), ("assistant", "a2")
    ]
    assert set(transcript[0]) == {"id", "role", "content", "created_at"}


async def test_append_turn_touches_conversation_updated_at(session_factory):
    from app.db.models import Conversation

    conversation_id = await ConversationRepository(session_factory).create("alice")
    async with session_factory() as session:
        await session.execute(
            update(Conversation).where(Conversation.id == conversation_id).values(updated_at=datetime(2000, 1, 1))
        )
        await session.commit()
    await MessageRepository(session_factory).append_turn(conversation_id, [HumanMessage(content="hi")])
    async with session_factory() as session:
        assert (await session.execute(select(Conversation.updated_at))).scalar_one().year > 2000


async def test_append_turn_returns_pool_ids(session_factory):
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = MessageRepository(session_factory)
    snapshot = {"query": "q", "items": [{"text": "t", "score": 0.3}]}

    ids = await repo.append_turn(
        conversation_id,
        [HumanMessage(content="q"), AIMessage(content="a")],
        low_confidence=[
            LowConfidenceRow("q", "retrieval_low_conf", "low score", retrieved_chunks=snapshot),
            LowConfidenceRow("q", "self_check", "unsupported"),
        ],
    )

    assert set(ids.messages) == {0, 1}
    assert len(ids.pool) == 2
    async with session_factory() as session:
        rows = {r.id: r for r in (await session.execute(select(LowConfidenceQuestion))).scalars()}
    assert rows[ids.pool[0]].retrieved_chunks == snapshot
    assert rows[ids.pool[1]].retrieved_chunks is None


async def test_add_pool_row(session_factory):
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = MessageRepository(session_factory)

    pool_id = await repo.add_pool_row(conversation_id, LowConfidenceRow("not helpful", "user_feedback", "thumbs down"))

    async with session_factory() as session:
        row = (await session.execute(select(LowConfidenceQuestion).where(LowConfidenceQuestion.id == pool_id))).scalar_one()
    assert row.source == "user_feedback"
    assert row.conversation_id == conversation_id
    assert row.raw_question == "not helpful"
