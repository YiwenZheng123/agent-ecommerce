import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from sqlalchemy import select

from app.db.models import Message
from app.memory.trimming import trim_history
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository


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

    assert [type(m) for m in history] == [HumanMessage, AIMessage, ToolMessage, AIMessage]
    assert history[0].content == "Where is my order 1?"
    assert history[1].content == ""
    assert history[1].tool_calls[0]["args"] == {"order_id": 1}
    assert history[1].tool_calls[0]["id"] == "c1"
    assert history[2].tool_call_id == "c1"
    assert history[3].content == "Order 1 has shipped."

    async with session_factory() as session:
        rows = (await session.execute(select(Message).order_by(Message.id))).scalars().all()
    assert rows[1].content is None
    assert rows[1].tool_calls == [{"id": "c1", "name": "lookup_order", "args": {"order_id": 1}}]
    assert rows[0].tool_calls is None


async def test_append_rejects_unsupported_message_type(session_factory):
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = MessageRepository(session_factory)

    with pytest.raises(TypeError):
        await repo.append_turn(conversation_id, [HumanMessage(content="hi"), SystemMessage(content="x")])

    assert await repo.load_history(conversation_id) == []


async def test_trimmed_history_starts_with_human(session_factory):
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = MessageRepository(session_factory)
    for n in (1, 2, 3):
        await repo.append_turn(conversation_id, _tool_turn(n))

    trimmed = trim_history(await repo.load_history(conversation_id), budget=130)  # default divisor is 1.5 chars/token, so ~1.5x the old 60

    assert trimmed
    assert isinstance(trimmed[0], HumanMessage)
    call_ids = {tc["id"] for m in trimmed if isinstance(m, AIMessage) for tc in m.tool_calls}
    for m in trimmed:
        if isinstance(m, ToolMessage):
            assert m.tool_call_id in call_ids
