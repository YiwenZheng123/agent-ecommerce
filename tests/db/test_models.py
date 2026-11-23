import pytest
from sqlalchemy import select

from app.db.enums import ConversationStatus, TicketStatus, TicketType
from app.db.models import (
    Conversation,
    EvalRun,
    Faq,
    FaithCase,
    KnowledgeChunk,
    LowConfidenceQuestion,
    Message,
    QaExtractionStaging,
    QaMinedConversation,
    ReviewQueue,
)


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


async def test_knowledge_tables_create_on_sqlite(session_factory):
    async with session_factory() as session:
        session.add(KnowledgeChunk(category="a", questions="q", answer="x"))
        await session.commit()
    async with session_factory() as session:
        chunk = (await session.execute(select(KnowledgeChunk))).scalar_one()
        assert chunk.vectorize_status == "pending"
        assert chunk.is_key_clause is False
        assert chunk.vector_id is None


async def test_chunk_pointers_self_reference(session_factory):
    async with session_factory() as session:
        first = KnowledgeChunk(category="a", questions="q1", answer="x1")
        second = KnowledgeChunk(category="a", questions="q2", answer="x2")
        session.add_all([first, second])
        await session.flush()
        first.next_chunk_id = second.id
        second.prev_chunk_id = first.id
        await session.commit()
        first_id, second_id = first.id, second.id
    async with session_factory() as session:
        first = await session.get(KnowledgeChunk, first_id)
        second = await session.get(KnowledgeChunk, second_id)
        assert first.next_chunk_id == second_id
        assert second.prev_chunk_id == first_id


async def test_staging_and_mined_tables(session_factory):
    async with session_factory() as session:
        conv = Conversation(user_id="u1")
        session.add(conv)
        await session.flush()
        session.add(QaExtractionStaging(batch_no="b", question="q", answer="a", category="returns"))
        session.add(QaMinedConversation(conversation_id=conv.id, batch_no="b", pair_count=0))
        await session.commit()
    async with session_factory() as session:
        staged = (await session.execute(select(QaExtractionStaging))).scalar_one()
        assert staged.status == "extracted"
        mined = (await session.execute(select(QaMinedConversation))).scalar_one()
        assert mined.pair_count == 0


async def test_low_confidence_question_roundtrip(session_factory):
    async with session_factory() as session:
        conv = Conversation(user_id="u1")
        session.add(conv)
        await session.flush()
        session.add(
            LowConfidenceQuestion(
                conversation_id=conv.id, raw_question="ugh where is my stuff??", source="self_check", reason="no evidence"
            )
        )
        await session.commit()
        conv_id = conv.id
    async with session_factory() as session:
        row = (await session.execute(select(LowConfidenceQuestion))).scalar_one()
        assert row.conversation_id == conv_id
        assert row.raw_question == "ugh where is my stuff??"
        assert row.source == "self_check"
        assert row.reason == "no evidence"
        assert row.created_at is not None


async def test_faith_case_defaults(session_factory):
    async with session_factory() as session:
        session.add(FaithCase(eval_id="A43", bucket="A_policy", query="q", answer="a", reason="r"))
        await session.commit()
    async with session_factory() as session:
        case = (await session.execute(select(FaithCase))).scalar_one()
        assert case.status == "未解决"
        assert case.seen_count == 1
        assert case.strategy == "hybrid_rerank"
        assert case.citations is None
        assert case.first_seen_at is not None and case.last_seen_at is not None


async def test_faith_case_citations_json(session_factory):
    citations = [{"n": 1, "chunk_id": 7, "section_path": "Returns", "question": "q", "answer": "a"}]
    async with session_factory() as session:
        session.add(FaithCase(eval_id="B1", bucket="B_model", query="q", answer="a", reason="r", citations=citations))
        await session.commit()
    async with session_factory() as session:
        assert (await session.execute(select(FaithCase))).scalar_one().citations == citations


async def test_knowledge_chunk_product_category_default(session_factory):
    async with session_factory() as session:
        session.add(KnowledgeChunk(category="a", questions="q", answer="x"))
        await session.commit()
    async with session_factory() as session:
        assert (await session.execute(select(KnowledgeChunk))).scalar_one().product_category == "general"


async def test_ticket_refund_columns_default_to_null(session_factory):
    from app.db.models import Ticket

    async with session_factory() as session:
        conv = Conversation(user_id="u1")
        session.add(conv)
        await session.flush()
        session.add(Ticket(ticket_no="T20261118001", conversation_id=conv.id, description="d", ticket_type="售后"))
        session.add(
            Ticket(
                ticket_no="T20261118002",
                conversation_id=conv.id,
                description="d",
                ticket_type="售后",
                order_id="1003",
                refund_reason="defective",
            )
        )
        await session.commit()
    async with session_factory() as session:
        rows = {t.ticket_no: t for t in (await session.execute(select(Ticket))).scalars()}
    assert (rows["T20261118001"].order_id, rows["T20261118001"].refund_reason) == (None, None)
    assert (rows["T20261118002"].order_id, rows["T20261118002"].refund_reason) == ("1003", "defective")


async def test_review_queue_defaults(session_factory):
    async with session_factory() as session:
        session.add(ReviewQueue(normalized_question="退货运费谁出？"))
        await session.commit()
        row = (await session.execute(select(ReviewQueue))).scalar_one()
        assert row.occurrence_count == 1
        assert row.review_status == "待审"
        assert row.ai_suggested_answer is None and row.approved_answer is None
        assert row.created_at is not None and row.updated_at is not None


async def test_eval_run_defaults_and_metrics_json(session_factory):
    metrics = {"recall_at_k": 0.82, "mrr": 0.71}
    async with session_factory() as session:
        session.add(EvalRun(dataset_size=50, metrics=metrics))
        await session.commit()
        row = (await session.execute(select(EvalRun))).scalar_one()
        assert row.triggered_by == "定时"
        assert row.metrics == metrics


async def test_lcq_snapshot_and_match_roundtrip(session_factory):
    snapshot = {"query": "q", "items": []}
    async with session_factory() as session:
        review = ReviewQueue(normalized_question="q?")
        session.add(review)
        await session.flush()
        session.add(
            LowConfidenceQuestion(
                raw_question="q", source="retrieval_low_conf", retrieved_chunks=snapshot, matched_review_id=review.id
            )
        )
        await session.commit()
        row = (await session.execute(select(LowConfidenceQuestion))).scalar_one()
        assert row.retrieved_chunks == snapshot
        assert row.matched_review_id == review.id
