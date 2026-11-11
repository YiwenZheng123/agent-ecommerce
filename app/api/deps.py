from functools import lru_cache

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.memory.store import InMemorySessionStore, SessionStore
from app.prompts.customer_service import build_chat_prompt
from app.services.chat_service import ChatService
from app.services.extract_service import ExtractService, build_extraction_chain


@lru_cache
def get_session_store() -> SessionStore:
    return InMemorySessionStore()


@lru_cache
def get_chat_service() -> ChatService:
    settings = get_settings()
    return ChatService(
        model=get_chat_model(settings),
        store=get_session_store(),
        prompt=build_chat_prompt(settings.shop_name, settings.agent_name),
        history_token_budget=settings.history_token_budget,
    )


@lru_cache
def get_extract_service() -> ExtractService:
    settings = get_settings()
    model = get_chat_model(settings, temperature=0)
    return ExtractService(
        build_extraction_chain(model, settings.llm_structured_output_method)
    )
