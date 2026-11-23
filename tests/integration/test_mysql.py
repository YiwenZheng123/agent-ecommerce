import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from sqlalchemy import func, select, text

from app.db.engine import create_engine_from_url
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
    ids = (await messages.append_turn(conversation_id, turn)).messages

    # ch07: only the user message and the final answer are persisted.
    assert set(ids) == {0, 3}
    history = await messages.load_history(conversation_id)
    assert [type(m) for m in history] == [HumanMessage, AIMessage]
    assert history[0].content == "Where is order 1001?"
    assert history[1].content == "It is in transit."


async def test_kb_init_db_idempotent(throwaway_ch03_schema_url):
    from scripts.kb_init_db import main as kb_init_db

    first = await kb_init_db(throwaway_ch03_schema_url)
    assert first["altered"] == ["knowledge_chunks.product_category"]
    assert sorted(first["created"]) == ["faith_cases", "low_confidence_questions"]
    assert sorted(first["skipped"]) == ["knowledge_chunks", "qa_extraction_staging", "qa_mined_conversations"]

    second = await kb_init_db(throwaway_ch03_schema_url)
    assert second["created"] == []
    assert second["altered"] == []
    assert sorted(second["skipped"]) == [
        "faith_cases",
        "knowledge_chunks",
        "knowledge_chunks.product_category",
        "low_confidence_questions",
        "qa_extraction_staging",
        "qa_mined_conversations",
    ]

    engine = create_engine_from_url(throwaway_ch03_schema_url)
    try:
        async with engine.connect() as conn:
            ddl = (await conn.execute(text("SHOW CREATE TABLE knowledge_chunks"))).one()[1]
            faith = (await conn.execute(text("SHOW CREATE TABLE faith_cases"))).one()[1]
    finally:
        await engine.dispose()
    assert "fk_chunks_prev" in ddl
    assert "`product_category` varchar(32) NOT NULL DEFAULT 'general'" in ddl
    assert "idx_product_category" in ddl
    assert "'未解决','已解决','无需解决'" in faith


async def test_append_segment_keeps_updated_at_mysql(mysql_session_factory, created_conversations):
    """MySQL's ON UPDATE CURRENT_TIMESTAMP must not fire either when a background summary lands."""
    from datetime import datetime

    from sqlalchemy import delete, update

    from app.db.models import Conversation, ConversationSummary
    from app.repositories.summaries import SummaryRepository

    conversation_id = await ConversationRepository(mysql_session_factory).create("it-summary-user")
    created_conversations.append(conversation_id)
    try:
        async with mysql_session_factory() as session:
            await session.execute(
                update(Conversation).where(Conversation.id == conversation_id).values(updated_at=datetime(2000, 1, 1))
            )
            await session.commit()
        seq = await SummaryRepository(mysql_session_factory).append_segment(
            conversation_id, from_msg_id=1, upto_msg_id=5, content="x", inject_segments=3, inject_max_tokens=600
        )
        assert seq == 1
        async with mysql_session_factory() as session:
            conv = (await session.execute(select(Conversation).where(Conversation.id == conversation_id))).scalar_one()
        assert conv.updated_at == datetime(2000, 1, 1)
        assert (conv.summary_upto_msg_id, conv.summary) == (5, "x")
    finally:
        async with mysql_session_factory() as session:
            await session.execute(delete(ConversationSummary).where(ConversationSummary.conversation_id == conversation_id))
            await session.commit()
