import pytest
from sqlalchemy import select

from app.db.enums import ConversationStatus, TicketStatus, TicketType
from app.db.models import Conversation, Faq, Message


@pytest.mark.parametrize("enum_cls", [ConversationStatus, TicketType, TicketStatus])
def test_enum_round_trip(enum_cls):
    for member in enum_cls:
        assert enum_cls.from_db(member.to_db()) == member
    assert TicketType.after_sales.to_db() == "售后"
    assert ConversationStatus.escalated.to_db() == "已转人工"


async def test_create_all_and_autoincrement(session_factory):
    async with session_factory() as session:
        a, b = Conversation(user_id="u1"), Conversation(user_id="u1")
        session.add_all([a, b])
        await session.commit()
        await session.refresh(a)
        await session.refresh(b)
        assert (a.id, b.id) == (1, 2)
        assert a.status == "进行中"
        assert a.created_at is not None


async def test_message_tool_calls_json(session_factory):
    calls = [{"id": "c1", "name": "query_order", "args": {"order_id": "1001"}}]
    async with session_factory() as session:
        conv = Conversation(user_id="u1")
        session.add(conv)
        await session.flush()
        session.add(Message(conversation_id=conv.id, role="assistant", tool_calls=calls))
        await session.commit()
    async with session_factory() as session:
        msg = (await session.execute(select(Message))).scalar_one()
        assert msg.tool_calls == calls
        assert msg.content is None


async def test_seed_sql_loads_on_sqlite(seeded_session_factory):
    async with seeded_session_factory() as session:
        rows = (await session.execute(select(Faq))).scalars().all()
    assert len(rows) == 12
    assert any("return" in r.question.lower() for r in rows)
    for r in rows:
        text = (r.question + r.answer).lower()
        assert "shipping" not in text and "postage" not in text
