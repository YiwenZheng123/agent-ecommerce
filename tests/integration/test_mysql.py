import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from sqlalchemy import func, select, text

from app.db.enums import ConversationStatus, TicketType
from app.db.models import Faq
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.tickets import TicketRepository
from tests.integration.conftest import DEFAULT_DATABASE_URL

pytestmark = pytest.mark.mysql


async def test_schema_and_seed(mysql_session_factory):
    async with mysql_session_factory() as session:
        tables = {row[0] for row in await session.execute(text("SHOW TABLES"))}
        assert {"conversations", "messages", "faq", "tickets"} <= tables
        faq_count = (await session.execute(select(func.count()).select_from(Faq))).scalar_one()
    assert faq_count == 12


async def test_chinese_enum_round_trip(mysql_session_factory, created_conversations):
    conversations = ConversationRepository(mysql_session_factory)
    tickets = TicketRepository(mysql_session_factory)
    conversation_id = await conversations.create("it-enum-user")
    created_conversations.append(conversation_id)

    record = await tickets.create(conversation_id, "Item arrived broken", TicketType.after_sales)

    async with mysql_session_factory() as session:
        raw_type = (
            await session.execute(
                text("SELECT ticket_type FROM tickets WHERE ticket_no = :no"), {"no": record.ticket_no}
            )
        ).scalar_one()
        raw_status = (
            await session.execute(
                text("SELECT status FROM conversations WHERE id = :id"), {"id": conversation_id}
            )
        ).scalar_one()
    assert raw_type == "售后"
    assert raw_status == "已转人工"
    assert record.ticket_type is TicketType.after_sales
    assert await conversations.get_status(conversation_id) is ConversationStatus.escalated


async def test_ticket_no_on_mysql(mysql_session_factory, created_conversations):
    conversations = ConversationRepository(mysql_session_factory)
    tickets = TicketRepository(mysql_session_factory)
    conversation_id = await conversations.create("it-ticket-user")
    created_conversations.append(conversation_id)

    first = await tickets.create(conversation_id, "Wrong size", TicketType.after_sales)
    second = await tickets.create(conversation_id, "Slow delivery", TicketType.complaint)

    assert first.ticket_no[:9] == second.ticket_no[:9]  # same "T" + YYYYMMDD prefix
    assert int(second.ticket_no[9:]) == int(first.ticket_no[9:]) + 1


async def test_message_round_trip_mysql(mysql_session_factory, created_conversations):
    conversations = ConversationRepository(mysql_session_factory)
    messages = MessageRepository(mysql_session_factory)
    conversation_id = await conversations.create("it-message-user")
    created_conversations.append(conversation_id)

    turn = [
        HumanMessage(content="Where is order 1001?"),
        AIMessage(
            content="",
            tool_calls=[{"id": "call_1", "name": "query_logistics", "args": {"order_id": "1001"}, "type": "tool_call"}],
        ),
        ToolMessage(content='{"status": "in transit"}', tool_call_id="call_1"),
        AIMessage(content="It is in transit."),
    ]
    await messages.append_turn(conversation_id, turn)

    history = await messages.load_history(conversation_id)
    assert [type(m) for m in history] == [HumanMessage, AIMessage, ToolMessage, AIMessage]
    assert history[0].content == "Where is order 1001?"
    assert history[1].tool_calls[0]["id"] == "call_1"
    assert history[1].tool_calls[0]["name"] == "query_logistics"
    assert history[1].tool_calls[0]["args"] == {"order_id": "1001"}
    assert history[2].tool_call_id == "call_1"
    assert history[3].content == "It is in transit."


async def test_kb_init_db_idempotent(mysql_engine):
    from scripts.kb_init_db import main as kb_init_db

    url = os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)
    await kb_init_db(url)
    second = await kb_init_db(url)
    assert second["created"] == []
    assert sorted(second["skipped"]) == ["knowledge_chunks", "qa_extraction_staging", "qa_mined_conversations"]
    async with mysql_engine.connect() as conn:
        tables = {row[0] for row in await conn.execute(text("SHOW TABLES"))}
        assert {"knowledge_chunks", "qa_extraction_staging", "qa_mined_conversations"} <= tables
        ddl = (await conn.execute(text("SHOW CREATE TABLE knowledge_chunks"))).one()[1]
    assert "fk_chunks_prev" in ddl
