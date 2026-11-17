import logging
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.db.engine import create_engine_from_url, make_session_factory
from app.knowledge.embedder import BgeM3Embedder
from app.knowledge.mining import build_llm_extractor
from app.knowledge.pipeline import RetrievalPipeline
from app.knowledge.query import Rewriter, Synonyms, build_rewriter
from app.knowledge.reranker import BgeReranker
from app.knowledge.self_check import build_self_checker
from app.knowledge.service import KnowledgeService
from app.knowledge.vector_store import MilvusVectorStore
from app.prompts.customer_service import build_chat_prompt
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.schemas.chat import ChatRequest
from app.services.chat_service import ChatService
from app.services.extract_service import ExtractService, build_extraction_chain
from app.tools import build_registry
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


@lru_cache
def get_engine() -> AsyncEngine:
    return create_engine_from_url(get_settings().database_url)


@lru_cache
def get_session_factory() -> async_sessionmaker[AsyncSession]:
    return make_session_factory(get_engine())


@lru_cache
def get_registry() -> ToolRegistry:
    return build_registry(get_settings())


@lru_cache
def get_embedder() -> BgeM3Embedder:
    """Loads BGE-M3 onto the GPU (seconds); preloaded by the lifespan when KB_PRELOAD is true."""
    settings = get_settings()
    return BgeM3Embedder(settings.embedding_model_dir, settings.embedding_device, settings.hf_home)


@lru_cache
def get_vector_store() -> MilvusVectorStore:
    """Cheap: the Milvus client connects lazily. The timeout keeps a down Milvus from hanging callers."""
    settings = get_settings()
    return MilvusVectorStore(
        settings.milvus_uri,
        settings.milvus_collection,
        BgeM3Embedder.dim,
        timeout=settings.tool_timeout_seconds,
    )


@lru_cache
def get_reranker() -> BgeReranker:
    """Loads bge-reranker-v2-m3 onto the GPU (seconds); preloaded by the lifespan when KB_PRELOAD is true."""
    settings = get_settings()
    return BgeReranker(settings.reranker_model_dir, settings.embedding_device, settings.hf_home)


@lru_cache
def get_rewriter() -> Rewriter:
    settings = get_settings()
    return build_rewriter(
        get_chat_model(settings, temperature=0),
        settings.llm_structured_output_method,
        timeout=settings.kb_rewrite_timeout_seconds,
    )


@lru_cache
def get_synonyms() -> Synonyms:
    return Synonyms.load(get_settings().kb_synonyms_file)


@lru_cache
def get_pipeline() -> RetrievalPipeline:
    settings = get_settings()
    return RetrievalPipeline(
        get_session_factory(),
        get_embedder(),
        get_vector_store(),
        get_reranker(),
        get_rewriter(),
        get_synonyms(),
        dense_top_k=settings.kb_dense_top_k,
        sparse_top_k=settings.kb_sparse_top_k,
        rrf_k=settings.kb_rrf_k,
        fusion_top_k=settings.kb_fusion_top_k,
        rerank_top_k=settings.kb_rerank_top_k,
        min_rerank_score=settings.kb_rerank_min_score,
    )


@lru_cache
def get_knowledge_service() -> KnowledgeService:
    """One instance per process, so its asyncio.Lock serialises the long /api/kb tasks."""
    settings = get_settings()
    return KnowledgeService(
        get_session_factory(),
        get_embedder(),
        get_vector_store(),
        settings,
        extractor=build_llm_extractor(
            get_chat_model(settings, temperature=0), settings.llm_structured_output_method
        ),
        pipeline=get_pipeline(),
    )


@lru_cache
def get_conversation_repository() -> ConversationRepository:
    return ConversationRepository(get_session_factory())


@lru_cache
def get_chat_service() -> ChatService:
    settings = get_settings()
    session_factory = get_session_factory()
    return ChatService(
        model=get_chat_model(settings),
        registry=get_registry(),
        prompt=build_chat_prompt(settings.shop_name, settings.agent_name),
        messages=MessageRepository(session_factory),
        session_factory=session_factory,
        history_token_budget=settings.history_token_budget,
        max_results=settings.tool_max_results,
        max_calls_per_turn=settings.tool_max_calls_per_turn,
        knowledge=get_pipeline(),
        self_checker=build_self_checker(
            get_chat_model(settings, temperature=0),
            settings.llm_structured_output_method,
            timeout=settings.kb_self_check_timeout_seconds,
        ),
    )


async def resolve_conversation(
    request: ChatRequest,
    repo: Annotated[ConversationRepository, Depends(get_conversation_repository)],
) -> int:
    """Create a new conversation or verify ownership of an existing one (404 / 503 before streaming)."""
    try:
        if request.conversation_id is None:
            return await repo.create(request.user_id)
        owned = await repo.get_owned(request.conversation_id, request.user_id)
    except (OperationalError, InterfaceError):
        logger.exception("Database unavailable while resolving conversation")
        raise HTTPException(503, "Database unavailable. Please try again later.") from None
    if owned is None:
        raise HTTPException(404, "Conversation not found.")
    return owned


@lru_cache
def get_extract_service() -> ExtractService:
    settings = get_settings()
    model = get_chat_model(settings, temperature=0)
    return ExtractService(
        build_extraction_chain(model, settings.llm_structured_output_method)
    )
