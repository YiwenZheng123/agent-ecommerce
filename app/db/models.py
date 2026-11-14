from datetime import datetime
from typing import Any

from sqlalchemy import JSON, BigInteger, Boolean, DateTime, Enum, ForeignKey, Index, Integer, String, Text, func, text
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
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())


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


# Index names carry a table prefix where the DDL name would clash with another table's index in SQLite
# (index names are database-global there). The MySQL tables come from db/init/03_knowledge.sql, which keeps
# the original names; the ORM only creates these tables on SQLite.
class KnowledgeChunk(Base):
    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        Index("idx_kc_category", "category"),
        Index("idx_kc_vectorize_status", "vectorize_status"),
    )

    id: Mapped[int] = mapped_column(PK_TYPE, primary_key=True, autoincrement=True)
    category: Mapped[str] = mapped_column(String(255))
    questions: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    section_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    content_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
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
