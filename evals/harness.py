"""Shared eval setup: in-memory SQLite + seed data + the real upstream model + default tools."""

from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.llm import get_chat_model
from app.db.engine import create_engine_from_url, load_sql_file, make_session_factory
from app.db.models import Base
from app.knowledge.retriever import KnowledgeRetriever
from app.prompts.customer_service import build_chat_prompt
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.services.chat_service import ChatService
from app.tools import build_registry

SEED_PATH = Path(__file__).resolve().parent.parent / "db" / "init" / "02_seed.sql"


async def build_eval_stack(
    settings: Settings,
    knowledge: KnowledgeRetriever | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> tuple[ChatService, ConversationRepository, MessageRepository]:
    """Like build_eval_service, but also returns the message repository (for inspecting history).

    Without `session_factory` a fresh seeded in-memory SQLite is used; pass one (e.g. the real
    MySQL) when retrieval needs the `done` knowledge rows stored there.
    """
    if session_factory is None:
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
        knowledge=knowledge,
    )
    return service, ConversationRepository(session_factory), messages


async def build_eval_service(
    settings: Settings, knowledge: KnowledgeRetriever | None = None
) -> tuple[ChatService, ConversationRepository]:
    """Build a ChatService on a fresh in-memory database (no Docker needed unless `knowledge` is real)."""
    service, conversations, _ = await build_eval_stack(settings, knowledge=knowledge)
    return service, conversations


def require_knowledge(store, settings: Settings) -> int:
    """Preflight for evals that need the real KB: returns the Milvus row count or exits the process."""
    from app.knowledge.vector_store import KnowledgeUnavailableError

    try:
        count = store.count()
    except KnowledgeUnavailableError as exc:
        raise SystemExit(
            f"Milvus is unreachable at {settings.milvus_uri} ({exc}). Start it with `make db-up` and retry."
        ) from None
    if count == 0:
        raise SystemExit(
            f"Milvus collection '{settings.milvus_collection}' is empty. "
            "Build the KB first: `make kb-build` then `make kb-vectorize`."
        )
    return count


def build_real_knowledge(settings: Settings) -> tuple[KnowledgeRetriever, AsyncEngine]:
    """The production retriever: BGE-M3 on the GPU + Milvus + the `done` rows of the Docker MySQL.

    The retriever has its own MySQL session factory, so the chat data can stay in the harness SQLite.
    The caller disposes of the returned engine. Exits with a clear message when Milvus is unreachable
    or the collection is empty, instead of every query_faq call reporting "temporarily unavailable".
    """
    from app.knowledge.embedder import BgeM3Embedder
    from app.knowledge.vector_store import MilvusVectorStore

    store = MilvusVectorStore(
        settings.milvus_uri, settings.milvus_collection, BgeM3Embedder.dim, timeout=settings.tool_timeout_seconds
    )
    require_knowledge(store, settings)  # before loading the model: fail fast and cheap
    engine = create_engine_from_url(settings.database_url)
    embedder = BgeM3Embedder(settings.embedding_model_dir, settings.embedding_device, settings.hf_home)
    knowledge = KnowledgeRetriever(
        make_session_factory(engine), embedder, store, top_k=settings.kb_top_k, min_score=settings.kb_min_score
    )
    return knowledge, engine
