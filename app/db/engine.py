from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool


def create_engine_from_url(url: str) -> AsyncEngine:
    if url in ("sqlite+aiosqlite://", "sqlite+aiosqlite:///:memory:"):
        # One shared connection so every session sees the same in-memory database.
        return create_async_engine(url, poolclass=StaticPool, hide_parameters=True)
    return create_async_engine(url, pool_pre_ping=True, hide_parameters=True)


def make_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


def split_sql_statements(path: Path) -> list[str]:
    """Split a SQL file into statements (statements end with `;` at end of line)."""
    statements: list[str] = []
    buffer: list[str] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        buffer.append(line)
        if line.rstrip().endswith(";"):
            statements.append("\n".join(buffer).strip().removesuffix(";").strip())
            buffer = []
    if "".join(buffer).strip():
        statements.append("\n".join(buffer).strip())
    return statements


async def load_sql_file(conn: AsyncConnection, path: Path) -> None:
    """Run a SQL file statement by statement, skipping `SET NAMES`."""
    for stmt in split_sql_statements(path):
        if not stmt or stmt.upper().startswith("SET NAMES"):
            continue
        await conn.execute(text(stmt))
