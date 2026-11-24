"""Shared eval setup: the real upstream model, default tools, retrieval pipeline, rewriter and self-checker."""

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from sqlalchemy.ext.asyncio import AsyncEngine

from app.core.config import Settings
from app.core.llm import get_chat_model
from app.db.engine import create_engine_from_url, make_session_factory
from app.knowledge.pipeline import RetrievalPipeline
from app.knowledge.query import Rewriter, build_rewriter
from app.knowledge.self_check import SelfChecker, build_self_checker
from app.memory import tokens
from app.prompts.customer_service import build_chat_prompt
from app.tools import build_registry
from app.tools.registry import ToolRegistry

def build_chat_parts(settings: Settings) -> tuple[ChatOpenAI, ToolRegistry, ChatPromptTemplate]:
    """The production chat model, tool registry and system prompt (used by the RAG eval)."""
    tokens.configure(settings.token_chars_per_token)
    return (
        get_chat_model(settings),
        build_registry(settings),
        build_chat_prompt(settings.shop_name, settings.agent_name),
    )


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
