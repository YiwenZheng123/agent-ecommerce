"""Bring an existing database up to the ch03 + ch04 knowledge schema.

db/init/*.sql only runs on a fresh MySQL volume, so for a database that already has data this script runs, in
order, the CREATE TABLE statements of db/init/03_knowledge.sql and 04_rag.sql whose table does not exist yet,
and the ALTER TABLE ... ADD COLUMN statements whose column does not exist yet. Safe to run repeatedly.
"""

import asyncio
import os
import re
import sys
from pathlib import Path

from sqlalchemy import text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.db.engine import create_engine_from_url, split_sql_statements  # noqa: E402

SQL_FILES = [ROOT / "db" / "init" / "03_knowledge.sql", ROOT / "db" / "init" / "04_rag.sql"]
DEFAULT_DATABASE_URL = "mysql+aiomysql://cs:cs@127.0.0.1:3307/customer_service?charset=utf8mb4"
CREATE_TABLE = re.compile(r"CREATE\s+TABLE\s+`?(\w+)`?", re.IGNORECASE)
ALTER_ADD_COLUMN = re.compile(r"ALTER\s+TABLE\s+`?(\w+)`?\s+ADD\s+COLUMN\s+`?(\w+)`?", re.IGNORECASE)
LEADING_COMMENTS = r"(--[^\n]*\n\s*)*"


def _database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    try:
        from app.core.config import get_settings

        return get_settings().database_url
    except Exception:
        return DEFAULT_DATABASE_URL


async def main(database_url: str | None = None) -> dict[str, list[str]]:
    engine = create_engine_from_url(database_url or _database_url())
    created: list[str] = []
    skipped: list[str] = []
    altered: list[str] = []
    try:
        async with engine.begin() as conn:
            for sql_file in SQL_FILES:
                for stmt in split_sql_statements(sql_file):
                    # Statements may start with leading `-- comment` lines.
                    if re.match(LEADING_COMMENTS + r"CREATE\s", stmt, re.IGNORECASE):
                        table = CREATE_TABLE.search(stmt).group(1)
                        if await _table_exists(conn, table):
                            skipped.append(table)
                            continue
                        await conn.exec_driver_sql(stmt)  # not text(): COMMENT strings contain colons
                        created.append(table)
                    elif re.match(LEADING_COMMENTS + r"ALTER\s", stmt, re.IGNORECASE):
                        match = ALTER_ADD_COLUMN.search(stmt)
                        if not match:
                            raise RuntimeError(f"unsupported ALTER statement in {sql_file.name}: {stmt[:80]!r}")
                        label = f"{match.group(1)}.{match.group(2)}"
                        if await _column_exists(conn, match.group(1), match.group(2)):
                            skipped.append(label)
                            continue
                        await conn.exec_driver_sql(stmt)
                        altered.append(label)
    finally:
        await engine.dispose()
    return {"created": created, "skipped": skipped, "altered": altered}


async def _table_exists(conn, table: str) -> bool:
    row = await conn.execute(
        text("SELECT 1 FROM information_schema.tables WHERE table_schema = DATABASE() AND table_name = :t"),
        {"t": table},
    )
    return row.first() is not None


async def _column_exists(conn, table: str, column: str) -> bool:
    row = await conn.execute(
        text(
            "SELECT 1 FROM information_schema.COLUMNS "
            "WHERE table_schema = DATABASE() AND table_name = :t AND column_name = :c"
        ),
        {"t": table, "c": column},
    )
    return row.first() is not None


if __name__ == "__main__":
    result = asyncio.run(main())
    print(f"created: {result['created']} altered: {result['altered']} skipped: {result['skipped']}")
