import asyncio
import os
import uuid

import pytest
import pytest_asyncio
from sqlalchemy import delete, text
from sqlalchemy.exc import InterfaceError, OperationalError

from app.db.engine import create_engine_from_url, make_session_factory, split_sql_statements
from app.db.models import Conversation, Message, Ticket

# Same default as Settings.database_url; Settings is not built here because it requires an API key.
DEFAULT_DATABASE_URL = "mysql+aiomysql://cs:cs@127.0.0.1:3307/customer_service?charset=utf8mb4"


@pytest_asyncio.fixture
async def mysql_engine():
    engine = create_engine_from_url(os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL))
    try:
        async def _ping() -> None:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))

        await asyncio.wait_for(_ping(), 3)
    except (OSError, OperationalError, InterfaceError, TimeoutError) as exc:
        await engine.dispose()
        pytest.skip(f"MySQL not reachable ({type(exc).__name__}); run make db-up")
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def mysql_session_factory(mysql_engine):
    return make_session_factory(mysql_engine)


@pytest_asyncio.fixture
async def throwaway_kb_session_factory(mysql_engine):
    """A session factory on a fresh, temporary MySQL schema holding only `knowledge_chunks`; dropped at teardown.

    Real-backend knowledge tests run vectorize over *every* pending row, so they must never see the dev
    `customer_service.knowledge_chunks`. Creating a schema needs an account with CREATE privilege: the compose
    root account by default, override with KB_TEST_ADMIN_DATABASE_URL.
    """
    from sqlalchemy.engine import make_url

    from app.db.models import Base, KnowledgeChunk

    base = make_url(os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL))
    admin_url = os.environ.get(
        "KB_TEST_ADMIN_DATABASE_URL",
        base.set(username="root", password="root", database=None).render_as_string(hide_password=False),
    )
    schema = f"kb_test_{uuid.uuid4().hex[:12]}"
    admin = create_engine_from_url(admin_url)
    async with admin.begin() as conn:
        await conn.exec_driver_sql(f"CREATE DATABASE `{schema}` CHARACTER SET utf8mb4")
    engine = create_engine_from_url(make_url(admin_url).set(database=schema).render_as_string(hide_password=False))
    try:
        async with engine.begin() as conn:
            await conn.run_sync(lambda sync: Base.metadata.create_all(sync, tables=[KnowledgeChunk.__table__]))
        yield make_session_factory(engine)
    finally:
        await engine.dispose()
        async with admin.begin() as conn:
            await conn.exec_driver_sql(f"DROP DATABASE IF EXISTS `{schema}`")
        await admin.dispose()


@pytest_asyncio.fixture
async def throwaway_ch03_schema_url(mysql_engine):
    """URL of a fresh, temporary MySQL schema holding the ch01-ch03 tables (01 + 03 DDL, no ch04); dropped at teardown."""
    from pathlib import Path

    from sqlalchemy.engine import make_url

    init_dir = Path(__file__).resolve().parents[2] / "db" / "init"
    base = make_url(os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL))
    admin_url = os.environ.get(
        "KB_TEST_ADMIN_DATABASE_URL",
        base.set(username="root", password="root", database=None).render_as_string(hide_password=False),
    )
    schema = f"kb_test_{uuid.uuid4().hex[:12]}"
    schema_url = make_url(admin_url).set(database=schema).render_as_string(hide_password=False)
    admin = create_engine_from_url(admin_url)
    async with admin.begin() as conn:
        await conn.exec_driver_sql(f"CREATE DATABASE `{schema}` CHARACTER SET utf8mb4")
    engine = create_engine_from_url(schema_url)
    try:
        async with engine.begin() as conn:
            for name in ("01_schema.sql", "03_knowledge.sql"):  # exec_driver_sql: COMMENT strings contain colons
                for stmt in split_sql_statements(init_dir / name):
                    if not stmt.upper().startswith("SET NAMES"):
                        await conn.exec_driver_sql(stmt)
        yield schema_url
    finally:
        await engine.dispose()
        async with admin.begin() as conn:
            await conn.exec_driver_sql(f"DROP DATABASE IF EXISTS `{schema}`")
        await admin.dispose()


@pytest_asyncio.fixture
async def created_conversations(mysql_session_factory):
    """Collects conversation ids created by a test; removes their rows at teardown."""
    ids: list[int] = []
    yield ids
    async with mysql_session_factory() as session:
        for conversation_id in ids:
            await session.execute(delete(Ticket).where(Ticket.conversation_id == conversation_id))
            await session.execute(delete(Message).where(Message.conversation_id == conversation_id))
            await session.execute(delete(Conversation).where(Conversation.id == conversation_id))
        await session.commit()
