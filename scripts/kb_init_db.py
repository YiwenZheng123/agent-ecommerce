"""Create the ch03 knowledge tables on an existing database.

db/init/*.sql only runs on a fresh MySQL volume, so for a database that already has data this script runs
the CREATE TABLE statements of db/init/03_knowledge.sql whose table does not exist yet. Safe to run repeatedly.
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

SQL_FILE = ROOT / "db" / "init" / "03_knowledge.sql"
DEFAULT_DATABASE_URL = "mysql+aiomysql://cs:cs@127.0.0.1:3307/customer_service?charset=utf8mb4"
CREATE_TABLE = re.compile(r"CREATE\s+TABLE\s+`?(\w+)`?", re.IGNORECASE)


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
    try:
        async with engine.begin() as conn:
            existing = {
                row[0].lower()
                for row in await conn.execute(
                    text("SELECT table_name FROM information_schema.tables WHERE table_schema = DATABASE()")
                )
            }
            for stmt in split_sql_statements(SQL_FILE):
                # Statements may start with a leading `-- comment` line.
                match = CREATE_TABLE.search(stmt)
                if not match or not re.match(r"(--[^\n]*\n\s*)*CREATE\s", stmt, re.IGNORECASE):
                    continue
                table = match.group(1)
                if table.lower() in existing:
                    skipped.append(table)
                    continue
                await conn.exec_driver_sql(stmt)  # not text(): COMMENT strings contain colons
                created.append(table)
    finally:
        await engine.dispose()
    return {"created": created, "skipped": skipped}


if __name__ == "__main__":
    result = asyncio.run(main())
    print(f"created: {result['created']} skipped: {result['skipped']}")
