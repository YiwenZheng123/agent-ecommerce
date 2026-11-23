from datetime import datetime
from typing import Any

from sqlalchemy import JSON, BigInteger, Boolean, DateTime, Enum, ForeignKey, Index, Integer, String, Text, UniqueConstraint, func, text
from sqlalchemy.dialects import mysql
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

PK_TYPE = BigInteger().with_variant(mysql.BIGINT(unsigned=True), "mysql").with_variant(Integer, "sqlite")
FK_TYPE = BigInteger().with_variant(mysql.BIGINT(unsigned=True), "mysql")


class Base(DeclarativeBase):
    pass


class Conversation(Base):
    __tablename__ = "conversations"
    __table_args__ = (Index("idx_user_id", "user_id"),)

    id: Mapped[int] = mapped_column(PK_TYPE, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(
        Enum("进行中", "已转人工", "已结束", native_enum=True, name="conversation_status"),
        server_default="进行中",
        default="进行中",
    )
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary_upto_msg_id: Mapped[int | None] = mapped_column(FK_TYPE, nullable=True)
    layer1_from_msg_id: Mapped[int | None] = mapped_column(FK_TYPE, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())


class ConversationSummary(Base):
    __tablename__ = "conversation_summaries"
    __table_args__ = (
        UniqueConstraint("conversation_id", "seq", name="uk_conv_seq"),
        Index("idx_conv_upto", "conversation_id", "upto_msg_id"),
    )

    id: Mapped[int] = mapped_column(PK_TYPE, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(FK_TYPE)
    seq: Mapped[int] = mapped_column(Integer)
    from_msg_id: Mapped[int] = mapped_column(FK_TYPE)
    upto_msg_id: Mapped[int] = mapped_column(FK_TYPE)
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (Index("idx_conversation_id", "conversation_id"),)

    id: Mapped[int] = mapped_column(PK_TYPE, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(FK_TYPE, ForeignKey("conversations.id", name="fk_messages_conversation"))
    role: Mapped[str] = mapped_column(Enum("user", "assistant", "tool", native_enum=True, name="message_role"))
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    tool_calls: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    tool_call_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Faq(Base):
    __tablename__ = "faq"
    __table_args__ = (Index("idx_category", "category"),)

    id: Mapped[int] = mapped_column(PK_TYPE, primary_key=True, autoincrement=True)
    question: Mapped[str] = mapped_column(String(512))
    answer: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())


class Ticket(Base):
    __tablename__ = "tickets"
    __table_args__ = (Index("idx_tickets_conversation_id", "conversation_id"),)

    ticket_no: Mapped[str] = mapped_column(String(32), primary_key=True)
    conversation_id: Mapped[int] = mapped_column(FK_TYPE, ForeignKey("conversations.id", name="fk_tickets_conversation"))
    description: Mapped[str] = mapped_column(Text)
    ticket_type: Mapped[str] = mapped_column(Enum("售后", "投诉", "咨询", native_enum=True, name="ticket_type"))
    status: Mapped[str] = mapped_column(
        Enum("待处理", "已处理", native_enum=True, name="ticket_status"),
        server_default="待处理",
        default="待处理",
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    order_id: Mapped[str | None] = mapped_column(String(12), nullable=True)
    refund_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)


# Index names carry a table prefix where the DDL name would clash with another table's index in SQLite
# (index names are database-global there). The MySQL tables come from db/init/03_knowledge.sql and 04_rag.sql, which keeps
# the original names; the ORM only creates these tables on SQLite.
class KnowledgeChunk(Base):
    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        Index("idx_kc_category", "category"),
        Index("idx_kc_vectorize_status", "vectorize_status"),
        Index("idx_kc_product_category", "product_category"),
    )

    id: Mapped[int] = mapped_column(PK_TYPE, primary_key=True, autoincrement=True)
    category: Mapped[str] = mapped_column(String(255))
    questions: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    section_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    content_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    product_category: Mapped[str] = mapped_column(String(32), server_default="general", default="general")
    is_key_clause: Mapped[bool] = mapped_column(Boolean, server_default=text("0"), default=False)
    prev_chunk_id: Mapped[int | None] = mapped_column(
        FK_TYPE, ForeignKey("knowledge_chunks.id", name="fk_chunks_prev", ondelete="SET NULL"), nullable=True
    )
    next_chunk_id: Mapped[int | None] = mapped_column(
        FK_TYPE, ForeignKey("knowledge_chunks.id", name="fk_chunks_next", ondelete="SET NULL"), nullable=True
    )
    vector_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    vectorize_status: Mapped[str] = mapped_column(
        Enum("pending", "done", native_enum=True, name="vectorize_status"),
        server_default="pending",
        default="pending",
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())


class QaExtractionStaging(Base):
    __tablename__ = "qa_extraction_staging"
    __table_args__ = (
        Index("idx_staging_batch_no", "batch_no"),
        Index("idx_staging_status", "status"),
    )

    id: Mapped[int] = mapped_column(PK_TYPE, primary_key=True, autoincrement=True)
    batch_no: Mapped[str] = mapped_column(String(64))
    source_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(
        Enum("extracted", "kept", "discarded", native_enum=True, name="staging_status"),
        server_default="extracted",
        default="extracted",
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class QaMinedConversation(Base):
    __tablename__ = "qa_mined_conversations"
    __table_args__ = (Index("idx_mined_batch_no", "batch_no"),)

    conversation_id: Mapped[int] = mapped_column(
        FK_TYPE,
        ForeignKey("conversations.id", name="fk_mined_conversation", ondelete="CASCADE"),
        primary_key=True,
        autoincrement=False,
    )
    batch_no: Mapped[str] = mapped_column(String(64))
    pair_count: Mapped[int] = mapped_column(Integer, server_default=text("0"), default=0)
    mined_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ReviewQueue(Base):
    __tablename__ = "review_queue"
    __table_args__ = (Index("idx_review_status", "review_status"),)

    id: Mapped[int] = mapped_column(PK_TYPE, primary_key=True, autoincrement=True)
    normalized_question: Mapped[str] = mapped_column(String(512))
    ai_suggested_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    occurrence_count: Mapped[int] = mapped_column(Integer, server_default=text("1"), default=1)
    review_status: Mapped[str] = mapped_column(
        Enum("待审", "通过", "驳回", native_enum=True, name="review_status"),
        server_default="待审",
        default="待审",
    )
    approved_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())


class EvalRun(Base):
    __tablename__ = "eval_runs"
    __table_args__ = (Index("idx_created_at", "created_at"),)

    id: Mapped[int] = mapped_column(PK_TYPE, primary_key=True, autoincrement=True)
    triggered_by: Mapped[str] = mapped_column(
        Enum("定时", "手动", native_enum=True, name="eval_triggered_by"),
        server_default="定时",
        default="定时",
    )
    dataset_size: Mapped[int] = mapped_column(Integer)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class LowConfidenceQuestion(Base):
    __tablename__ = "low_confidence_questions"
    __table_args__ = (
        Index("idx_lcq_source", "source"),
        Index("idx_lcq_created_at", "created_at"),
        Index("idx_matched_review_id", "matched_review_id"),
    )

    id: Mapped[int] = mapped_column(PK_TYPE, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int | None] = mapped_column(
        FK_TYPE, ForeignKey("conversations.id", name="fk_lcq_conversation"), nullable=True
    )
    raw_question: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(
        Enum("retrieval_low_conf", "self_check", "user_feedback", native_enum=True, name="lcq_source")
    )
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    retrieved_chunks: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    matched_review_id: Mapped[int | None] = mapped_column(
        FK_TYPE, ForeignKey("review_queue.id", name="fk_lcq_review", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class FaithCase(Base):
    __tablename__ = "faith_cases"
    __table_args__ = (
        Index("uk_eval_id", "eval_id", unique=True),
        Index("idx_fc_status", "status"),
        Index("idx_fc_last_seen_at", "last_seen_at"),
    )

    id: Mapped[int] = mapped_column(PK_TYPE, primary_key=True, autoincrement=True)
    eval_id: Mapped[str] = mapped_column(String(16))
    bucket: Mapped[str] = mapped_column(String(24))
    query: Mapped[str] = mapped_column(String(512))
    strategy: Mapped[str] = mapped_column(String(24), server_default="hybrid_rerank", default="hybrid_rerank")
    answer: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(Text)
    citations: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    judge_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(
        Enum("未解决", "已解决", "无需解决", native_enum=True, name="faith_case_status"),
        server_default="未解决",
        default="未解决",
    )
    seen_count: Mapped[int] = mapped_column(Integer, server_default=text("1"), default=1)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    last_seen_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    resolution: Mapped[str | None] = mapped_column(String(300), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
