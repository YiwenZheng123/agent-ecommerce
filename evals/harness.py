"""Shared eval setup: in-memory SQLite + seed data + the real upstream model + default tools."""

from pathlib import Path

from app.core.config import Settings
from app.core.llm import get_chat_model
from app.db.engine import create_engine_from_url, load_sql_file, make_session_factory
from app.db.models import Base
from app.prompts.customer_service import build_chat_prompt
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.services.chat_service import ChatService
from app.tools import build_registry

SEED_PATH = Path(__file__).resolve().parent.parent / "db" / "init" / "02_seed.sql"


async def build_eval_stack(
    settings: Settings,
) -> tuple[ChatService, ConversationRepository, MessageRepository]:
    """Like build_eval_service, but also returns the message repository (for inspecting history)."""
    engine = create_engine_from_url("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await load_sql_file(conn, SEED_PATH)
    session_factory = make_session_factory(engine)
    messages = MessageRepository(session_factory)
    service = ChatService(
        get_chat_model(settings),
        build_registry(settings),
        build_chat_prompt(settings.shop_name, settings.agent_name),
        messages,
        session_factory,
        history_token_budget=settings.history_token_budget,
        max_results=settings.tool_max_results,
        max_calls_per_turn=settings.tool_max_calls_per_turn,
    )
    return service, ConversationRepository(session_factory), messages


async def build_eval_service(settings: Settings) -> tuple[ChatService, ConversationRepository]:
    """Build a ChatService on a fresh in-memory database (no Docker needed)."""
    service, conversations, _ = await build_eval_stack(settings)
    return service, conversations
