import asyncio
import os

import pytest
import pytest_asyncio
from sqlalchemy import delete, text
from sqlalchemy.exc import InterfaceError, OperationalError

from app.db.engine import create_engine_from_url, make_session_factory
from app.db.models import Conversation, Message, Ticket

# Same default as Settings.database_url; Settings is not built here because it requires an API key.
DEFAULT_DATABASE_URL = "mysql+aiomysql://cs:cs@127.0.0.1:3306/customer_service?charset=utf8mb4"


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
