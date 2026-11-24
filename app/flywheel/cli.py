"""Flywheel command line: `python -m app.flywheel.cli backfill` (`make flywheel-backfill`).

Processes every pool row with `matched_review_id IS NULL` (missed by the background task: failure, restart, or rows
from before ch09) and prints only the processed and failed counts. Exit codes: 0 success, 1 MySQL down or any row failed (it stays
unmatched for the next run), 2 usage error, 5 flywheel tables missing (run `make db-migrate-ch09`).
"""

import argparse
import asyncio
import sys
from typing import TYPE_CHECKING

from sqlalchemy.exc import InterfaceError, OperationalError, ProgrammingError

from app.core.config import Settings, get_settings

if TYPE_CHECKING:  # the real imports stay lazy (models, LangChain) until the command runs
    from app.flywheel.service import BackfillResult

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_NO_TABLES = 0, 1, 2, 5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.flywheel.cli", description="Flywheel tasks.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("backfill", help="normalize + dedup every unmatched low_confidence_questions row")
    return parser


async def _backfill(settings: Settings) -> "BackfillResult":
    from app.core.llm import get_chat_model
    from app.db.engine import create_engine_from_url, make_session_factory
    from app.flywheel.candidates import CandidateFinder
    from app.flywheel.normalizer import build_normalizer
    from app.flywheel.service import Flywheel
    from app.knowledge.embedder import BgeM3Embedder
    from app.repositories.review import ReviewRepository

    engine = create_engine_from_url(settings.database_url)  # connects on first use
    try:
        flywheel = Flywheel(
            ReviewRepository(make_session_factory(engine)),
            CandidateFinder(
                BgeM3Embedder(settings.embedding_model_dir, settings.embedding_device, settings.hf_home),
                settings.flywheel_candidates,
            ),
            build_normalizer(
                get_chat_model(settings, temperature=0),
                settings.llm_structured_output_method,
                timeout=settings.flywheel_timeout_seconds,
            ),
        )
        return await flywheel.backfill()
    finally:
        await engine.dispose()


async def amain(argv: list[str] | None = None) -> int:
    try:
        build_parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_USAGE
    try:
        result = await _backfill(get_settings())
    except (OperationalError, InterfaceError):
        print("MySQL is not reachable. Is Docker running? (`make db-up`)")
        return EXIT_ERROR
    except ProgrammingError:
        print("Flywheel tables are missing — run `make db-migrate-ch09`.")
        return EXIT_NO_TABLES
    print(f"processed {result.processed} failed {result.failed}")
    return EXIT_ERROR if result.failed else EXIT_OK


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(amain(argv))


if __name__ == "__main__":
    sys.exit(main())
