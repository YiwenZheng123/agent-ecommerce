"""Shared eval setup: in-memory SQLite + seed data + the real upstream model + default tools."""

from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import LEGACY_HISTORY_TOKEN_BUDGET, Settings
from app.core.llm import get_chat_model
from app.db.engine import create_engine_from_url, load_sql_file, make_session_factory
from app.db.models import Base
from app.knowledge.pipeline import RetrievalPipeline
from app.knowledge.query import Rewriter, build_rewriter
from app.knowledge.self_check import SelfChecker, build_self_checker
from app.memory import tokens
from app.prompts.customer_service import build_chat_prompt
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.services.chat_service import ChatService
from app.tools import build_registry
from app.tools.registry import ToolRegistry

SEED_PATH = Path(__file__).resolve().parent.parent / "db" / "init" / "02_seed.sql"


def build_chat_parts(settings: Settings) -> tuple[ChatOpenAI, ToolRegistry, ChatPromptTemplate]:
    """The production chat model, tool registry and system prompt (what ChatService is built from)."""
    tokens.configure(settings.token_chars_per_token)
    return (
        get_chat_model(settings),
        build_registry(settings),
        build_chat_prompt(settings.shop_name, settings.agent_name),
    )


async def build_eval_stack(
    settings: Settings,
    knowledge: RetrievalPipeline | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    self_checker: SelfChecker | None = None,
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
    model, registry, prompt = build_chat_parts(settings)
    service = ChatService(
        model,
        registry,
        prompt,
        messages,
        session_factory,
        history_token_budget=settings.history_token_budget or LEGACY_HISTORY_TOKEN_BUDGET,
        max_results=settings.tool_max_results,
        max_calls_per_turn=settings.tool_max_calls_per_turn,
        knowledge=knowledge,
        self_checker=self_checker,
    )
    return service, ConversationRepository(session_factory), messages


async def build_eval_service(
    settings: Settings, knowledge: RetrievalPipeline | None = None, self_checker: SelfChecker | None = None
) -> tuple[ChatService, ConversationRepository]:
    """Build a ChatService on a fresh in-memory database (no Docker needed unless `knowledge` is real)."""
    service, conversations, _ = await build_eval_stack(settings, knowledge=knowledge, self_checker=self_checker)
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


def build_real_self_checker(settings: Settings) -> SelfChecker:
    """The production per-lookup self-check (same model and settings as the API)."""
    return build_self_checker(
        get_chat_model(settings, temperature=0),
        settings.llm_structured_output_method,
        timeout=settings.kb_self_check_timeout_seconds,
    )


def build_real_rewriter(settings: Settings) -> Rewriter:
    """The production query rewriter (same model, method and timeout as the API)."""
    return build_rewriter(
        get_chat_model(settings, temperature=0),
        settings.llm_structured_output_method,
        timeout=settings.kb_rewrite_timeout_seconds,
    )


def build_real_pipeline(settings: Settings) -> tuple[RetrievalPipeline, AsyncEngine]:
    """The production retrieval pipeline: rewrite + synonyms + Milvus hybrid (dense + BM25, RRF) + the
    `done` rows of the Docker MySQL + bge-reranker-v2-m3, with the online settings.

    The pipeline has its own MySQL session factory, so the chat data can stay in the harness SQLite.
    The caller disposes of the returned engine. Exits with a clear message when Milvus is unreachable
    or the collection is empty, instead of every query_faq call reporting "temporarily unavailable".
    """
    from app.knowledge.embedder import BgeM3Embedder
    from app.knowledge.query import Synonyms
    from app.knowledge.reranker import BgeReranker
    from app.knowledge.vector_store import MilvusVectorStore

    store = MilvusVectorStore(
        settings.milvus_uri, settings.milvus_collection, BgeM3Embedder.dim, timeout=settings.tool_timeout_seconds
    )
    require_knowledge(store, settings)  # before loading the models: fail fast and cheap
    engine = create_engine_from_url(settings.database_url)
    pipeline = RetrievalPipeline(
        make_session_factory(engine),
        BgeM3Embedder(settings.embedding_model_dir, settings.embedding_device, settings.hf_home),
        store,
        BgeReranker(settings.reranker_model_dir, settings.embedding_device, settings.hf_home),
        build_real_rewriter(settings),
        Synonyms.load(settings.kb_synonyms_file),
        dense_top_k=settings.kb_dense_top_k,
        sparse_top_k=settings.kb_sparse_top_k,
        rrf_k=settings.kb_rrf_k,
        fusion_top_k=settings.kb_fusion_top_k,
        rerank_top_k=settings.rerank_top_k,
        min_rerank_score=settings.kb_rerank_min_score,
    )
    return pipeline, engine
