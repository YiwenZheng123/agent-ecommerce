import logging
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.db.engine import create_engine_from_url, make_session_factory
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
