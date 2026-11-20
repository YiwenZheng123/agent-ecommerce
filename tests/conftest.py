import os
import tempfile
from pathlib import Path

import pytest_asyncio

from app.db.engine import create_engine_from_url, load_sql_file, make_session_factory
from app.db.models import Base

# app.main runs create_app() at import (collection time), so redirect app.log away from the repo before any test module imports it.
os.environ["LOG_DIR"] = tempfile.mkdtemp(prefix="mewhelp-test-log-")

SEED_PATH = Path(__file__).resolve().parent.parent / "db" / "init" / "02_seed.sql"


@pytest_asyncio.fixture
async def engine():
    engine = create_engine_from_url("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def session_factory(engine):
    return make_session_factory(engine)


@pytest_asyncio.fixture
async def seeded_session_factory(engine, session_factory):
    async with engine.begin() as conn:
        await load_sql_file(conn, SEED_PATH)
    return session_factory
