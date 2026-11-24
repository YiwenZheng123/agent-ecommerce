import asyncio
import logging
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.core.llm import get_chat_model
from app.db.engine import create_engine_from_url, make_session_factory
from app.flywheel.candidates import CandidateFinder
from app.flywheel.eval_scheduler import EvalScheduler
from app.flywheel.normalizer import build_normalizer
from app.flywheel.service import Flywheel
from app.graph.agent import build_agent_graph
from app.graph.builder import GraphDeps, build_graph
from app.observability.langfuse import Tracing
from app.graph.intent import build_classifier
from app.graph.resolve import build_resolver
from app.graph.runner import GraphRunner, is_offered
from app.knowledge.confidence import ConfidencePolicy
from app.knowledge.embedder import BgeM3Embedder
from app.knowledge.mining import build_llm_extractor
from app.knowledge.pipeline import RetrievalPipeline
from app.knowledge.query import Rewriter, Synonyms, build_expander, build_rewriter
from app.knowledge.reranker import BgeReranker
from app.knowledge.self_check import build_self_checker
from app.knowledge.service import KnowledgeService
from app.knowledge.vector_store import MilvusVectorStore
from app.memory import tokens
from app.memory.budget import compute_budget
from app.memory.summarizer import Summarizer, build_compress_fn, build_summarize_fn
from app.prompts.customer_service import build_chat_prompt
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.review import ReviewRepository
from app.repositories.summaries import SummaryRepository
from app.schemas.chat import ChatRequest, ResumeRequest
from app.services.chat_service import ChatService
from app.services.extract_service import ExtractService, build_extraction_chain
from app.tools import build_registry
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

NO_PENDING_SELECTION_DETAIL = "No order selection is pending for this conversation."
ORDER_NOT_OFFERED_DETAIL = "The selected order was not offered for this conversation."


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
        rerank_top_k=settings.rerank_top_k,
        min_rerank_score=settings.kb_rerank_min_score,
        policy=ConfidencePolicy(
            w_top1=settings.kb_evidence_w_top1,
            w_count=settings.kb_evidence_w_count,
            w_margin=settings.kb_evidence_w_margin,
            w_key=settings.kb_evidence_w_key,
            min_item_score=settings.kb_evidence_min_item_score,
            threshold=settings.kb_evidence_min_confidence,
        ),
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


def get_message_repository(
    session_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory)],
) -> MessageRepository:
    return MessageRepository(session_factory)


@lru_cache
def get_summarizer() -> Summarizer:
    """One per process: its task map is the single-flight guard. Repositories take the session factory, so the
    background task opens its own sessions and never touches a request-scoped one."""
    settings = get_settings()
    session_factory = get_session_factory()
    model = get_chat_model(settings, temperature=0, model=settings.summary_model or None)
    return Summarizer(
        build_summarize_fn(model, settings.summary_timeout_seconds, settings.summary_max_chars),
        MessageRepository(session_factory),
        ConversationRepository(session_factory),
        SummaryRepository(session_factory),
        max_chars=settings.summary_max_chars,
        inject_segments=settings.summary_inject_segments,
        inject_max_tokens=settings.summary_inject_max_tokens,
        batch_max_tokens=compute_budget(settings).layer2,
        compress=build_compress_fn(model, settings.summary_timeout_seconds),
    )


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
        history_token_budget=compute_budget(settings).history,
        max_results=settings.tool_max_results,
        max_calls_per_turn=settings.tool_max_calls_per_turn,
        knowledge=get_pipeline(),
        self_checker=build_self_checker(
            get_chat_model(settings, temperature=0),
            settings.llm_structured_output_method,
            timeout=settings.kb_self_check_timeout_seconds,
        ),
    )


def agent_token_budget(settings: Settings) -> int:
    """Spec 14: AGENT_TOKEN_BUDGET unset -> MAX_AGENT_STEPS x MODEL_CONTEXT_WINDOW (a runaway guard only)."""
    return settings.agent_token_budget or settings.max_agent_steps * settings.model_context_window


def build_knowledge_agent() -> CompiledStateGraph:
    """The ch05 agent subgraph (self-check -> agent_llm -> tools) from settings and the process-wide singletons.

    Shared by the graph runner and the eval pipeline, so the eval exercises the same construction as the API."""
    settings = get_settings()
    return build_agent_graph(
        get_chat_model(settings, stream_usage=True),
        get_registry(),
        get_session_factory(),
        shop_name=settings.shop_name,
        agent_name=settings.agent_name,
        max_results=settings.tool_max_results,
        max_steps=settings.max_agent_steps,
        token_budget=agent_token_budget(settings),
        max_output_tokens=settings.max_output_tokens,
        tool_result_max_tokens=settings.tool_result_max_tokens,
        layer1_budget=compute_budget(settings).layer1,
        self_checker=build_self_checker(
            get_chat_model(settings, temperature=0),
            settings.llm_structured_output_method,
            timeout=settings.kb_self_check_timeout_seconds,
        ),
    )


def build_graph_runner(checkpointer: BaseCheckpointSaver) -> GraphRunner:
    """Wire the ch05 workflow graph from settings and the process-wide singletons (loads no model eagerly)."""
    settings = get_settings()
    session_factory = get_session_factory()
    registry = get_registry()
    messages = MessageRepository(session_factory)
    agent = build_knowledge_agent()
    deps = GraphDeps(
        resolver=build_resolver(
            get_chat_model(settings, temperature=0),
            settings.llm_structured_output_method,
            timeout=settings.resolve_timeout_seconds,
        ),
        history_turns=settings.resolve_history_turns,
        classifier=build_classifier(
            get_chat_model(settings, temperature=0),
            settings.llm_structured_output_method,
            timeout=settings.intent_timeout_seconds,
            min_confidence=settings.intent_min_confidence,
            small_model=(
                get_chat_model(settings, temperature=0, model=settings.intent_small_model)
                if settings.intent_cascade_enabled and settings.intent_small_model
                else None
            ),
            escalate_confidence=settings.intent_escalate_confidence,
        ),
        pipeline=get_pipeline(),
        agent=agent,
        messages=messages,
        shop_name=settings.shop_name,
        agent_name=settings.agent_name,
        # Spec 7.1: expansion runs at temperature 0.3 (build_expander does not set it).
        expander=build_expander(
            get_chat_model(settings, temperature=0.3),
            settings.llm_structured_output_method,
            timeout=settings.expand_timeout_seconds,
            count=settings.expand_query_count,
        ),
        registry=registry,
        session_factory=session_factory,
        max_results=settings.tool_max_results,
        conversations=get_conversation_repository(),
        summarizer=get_summarizer(),
        budget=compute_budget(settings),
        layer2_reply_chars=settings.layer2_reply_chars,
        layer2_tool_inline_tokens=settings.layer2_tool_inline_tokens,
        snapshot_top_n=settings.kb_snapshot_top_n,
        flywheel=get_flywheel(),
    )
    tracing = get_tracing()
    graph = build_graph(deps, checkpointer, tracing.callbacks())
    return GraphRunner(graph, registry, session_factory, messages, settings.tool_max_results, tracing=tracing)


async def get_graph_runner(request: Request) -> GraphRunner:
    """Built lazily on first use over the lifespan's checkpointer, then cached on app.state.

    Async so the cache check runs on the event loop; the build (which may load the retrieval models when
    KB_PRELOAD is false) runs in a thread. If two first requests race, the first stored runner wins, so
    every request shares one runner and its per-conversation locks.
    """
    state = request.app.state
    runner = getattr(state, "graph_runner", None)
    if runner is None:
        built = await asyncio.to_thread(build_graph_runner, state.checkpointer)
        runner = getattr(state, "graph_runner", None) or built
        state.graph_runner = runner
    return runner


async def check_user_input_length(request: ChatRequest) -> None:
    """422 before resolve_conversation runs, so an over-long message never creates a conversation row."""
    settings = get_settings()
    tokens.configure(settings.token_chars_per_token)  # never trust global divisor state set elsewhere
    limit = settings.max_user_input_tokens
    used = tokens.count_text_tokens(request.message)
    if used > limit:
        raise HTTPException(422, f"message too long: {used} tokens exceeds the {limit}-token limit")


async def resolve_conversation(
    request: ChatRequest,
    repo: Annotated[ConversationRepository, Depends(get_conversation_repository)],
) -> int:
    """Create a new conversation or verify ownership of an existing one (404 / 503 before streaming)."""
    if request.conversation_id is None:
        try:
            return await repo.create(request.user_id)
        except (OperationalError, InterfaceError):
            logger.exception("Database unavailable while resolving conversation")
            raise HTTPException(503, "Database unavailable. Please try again later.") from None
    return await _owned_conversation(repo, request.conversation_id, request.user_id)


async def _owned_conversation(repo: ConversationRepository, conversation_id: int, user_id: str) -> int:
    try:
        owned = await repo.get_owned(conversation_id, user_id)
    except (OperationalError, InterfaceError):
        logger.exception("Database unavailable while resolving conversation")
        raise HTTPException(503, "Database unavailable. Please try again later.") from None
    if owned is None:
        raise HTTPException(404, "Conversation not found.")
    return owned


async def resolve_pending_selection(
    request: ResumeRequest,
    repo: Annotated[ConversationRepository, Depends(get_conversation_repository)],
    runner: Annotated[GraphRunner, Depends(get_graph_runner)],
) -> int:
    """Spec 8.2 checks, in order, before the resume stream opens: ownership (404 / 503), a pending order
    picker (409), the selected order among the offered ones (422). The runner re-checks under its lock."""
    conversation_id = await _owned_conversation(repo, request.conversation_id, request.user_id)
    picker = await runner.pending_picker(conversation_id)
    if picker is None:
        raise HTTPException(409, NO_PENDING_SELECTION_DETAIL)
    if not is_offered(picker, request.order_id):
        raise HTTPException(422, ORDER_NOT_OFFERED_DETAIL)
    return conversation_id


@lru_cache
def get_tracing() -> Tracing:
    """One per process, built by the lifespan: the Langfuse client and its callback handler (a no-op without keys)."""
    return Tracing.from_settings(get_settings())


class _SharedEmbedder:
    """The process-wide BGE-M3, resolved on first encode: building the flywheel at startup must not load the model
    when KB_PRELOAD is false."""

    dim = BgeM3Embedder.dim

    def encode(self, texts: list[str]) -> list[list[float]]:
        return get_embedder().encode(texts)


@lru_cache
def get_flywheel() -> Flywheel | None:
    """One per process: its lock serialises dedup and its task set keeps background runs alive. Built by the
    lifespan before any request (a cold-start race would build two). None when it cannot be built: chat and
    feedback carry on and pool rows wait for `make flywheel-backfill`."""
    settings = get_settings()
    try:
        return Flywheel(
            ReviewRepository(get_session_factory()),
            CandidateFinder(_SharedEmbedder(), settings.flywheel_candidates),
            build_normalizer(
                get_chat_model(settings, temperature=0),
                settings.llm_structured_output_method,
                timeout=settings.flywheel_timeout_seconds,
            ),
        )
    except Exception as exc:  # the type only: a message could carry configuration values
        logger.warning("flywheel disabled: construction failed with %s", type(exc).__name__)
        return None


def get_review_repository(
    session_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory)],
) -> ReviewRepository:
    return ReviewRepository(session_factory)


async def run_retrieval_eval() -> None:
    """One retrieval-segment run over the live pipeline, written to eval_runs (the scheduler's job)."""
    from evals.run_eval_pipeline import build_retrieval_deps, run_pipeline  # lazy: evals sits beside app

    outcome = await run_pipeline(await build_retrieval_deps(), retrieval_only=True)
    run_id = await ReviewRepository(get_session_factory()).add_eval_run(outcome.dataset_size, outcome.metrics)
    logger.info("eval run id=%s retrieval_only recall5=%s", run_id, outcome.metrics["recall_at_5"])


@lru_cache
def get_eval_scheduler() -> EvalScheduler:
    """One per process, built by the lifespan: its single-flight state is what coalesces back-to-back approvals."""
    return EvalScheduler(run_retrieval_eval)


@lru_cache
def get_extract_service() -> ExtractService:
    settings = get_settings()
    model = get_chat_model(settings, temperature=0)
    return ExtractService(
        build_extraction_chain(model, settings.llm_structured_output_method)
    )
