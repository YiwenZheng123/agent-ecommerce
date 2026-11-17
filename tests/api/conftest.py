import json
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import RunnableLambda

from app.api.deps import (
    get_chat_service,
    get_conversation_repository,
    get_embedder,
    get_engine,
    get_extract_service,
    get_knowledge_service,
    get_pipeline,
    get_registry,
    get_reranker,
    get_rewriter,
    get_session_factory,
    get_synonyms,
    get_vector_store,
)
from app.core.config import Settings, get_settings
from app.prompts.customer_service import build_chat_prompt
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.schemas.extraction import AfterSalesTicket, RequestType
from app.services.chat_service import ChatService
from app.services.extract_service import ExtractService
from app.tools import build_registry
from tests.fakes import ToolScriptedChatModel
from tests.knowledge.fakes import make_fake_pipeline

TICKET = AfterSalesTicket(
    order_id="A1001",
    request_type=RequestType.return_refund,
    expected_solution="Return the item and get a refund.",
    reason="Damaged item",
    missing_fields=[],
)


def parse_sse(text: str) -> list[tuple[str | None, dict]]:
    """Parse an SSE body into (event, data) tuples; ignores ':' comment lines."""
    events: list[tuple[str | None, dict]] = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        event: str | None = None
        data_lines: list[str] = []
        for line in block.split("\n"):
            if not line or line.startswith(":"):
                continue
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event":
                event = value
            elif field == "data":
                data_lines.append(value)
        if data_lines:
            events.append((event, json.loads("\n".join(data_lines))))
    return events


@dataclass
class Env:
    client: TestClient
    model: ToolScriptedChatModel
    session_factory: object


def _clear_caches() -> None:
    get_settings.cache_clear()
    get_engine.cache_clear()
    get_session_factory.cache_clear()
    get_registry.cache_clear()
    get_conversation_repository.cache_clear()
    get_chat_service.cache_clear()
    get_extract_service.cache_clear()
    get_embedder.cache_clear()
    get_vector_store.cache_clear()
    get_reranker.cache_clear()
    get_rewriter.cache_clear()
    get_synonyms.cache_clear()
    get_pipeline.cache_clear()
    get_knowledge_service.cache_clear()


@pytest.fixture
def make_env(monkeypatch, tmp_path, session_factory):
    """Factory: build an app wired to fakes (never reads the real .env)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("KB_PRELOAD", "false")  # never load BGE-M3 in API tests
    _clear_caches()

    def _make(responses=None, fail_on_call=None, extract_chain=None, knowledge=None) -> Env:
        from app.main import create_app  # lazy: module-level app needs the key

        app = create_app()
        if responses is None:
            responses = [[AIMessageChunk(content="Hel"), AIMessageChunk(content="lo")]]
        model = ToolScriptedChatModel(responses=responses, fail_on_call=fail_on_call)
        settings = Settings(llm_api_key="sk-test")
        pipeline = make_fake_pipeline(session_factory)
        service = ChatService(
            model,
            build_registry(settings),
            build_chat_prompt("Acme Store", "Ava"),
            MessageRepository(session_factory),
            session_factory,
            history_token_budget=2000,
            max_results=settings.tool_max_results,
            max_calls_per_turn=settings.tool_max_calls_per_turn,
            knowledge=knowledge if knowledge is not None else pipeline,
        )
        extract = ExtractService(extract_chain or RunnableLambda(lambda _: TICKET))
        app.dependency_overrides[get_session_factory] = lambda: session_factory
        app.dependency_overrides[get_conversation_repository] = (
            lambda: ConversationRepository(session_factory)
        )
        app.dependency_overrides[get_pipeline] = lambda: pipeline
        app.dependency_overrides[get_chat_service] = lambda: service
        app.dependency_overrides[get_extract_service] = lambda: extract
        return Env(TestClient(app), model, session_factory)

    yield _make
    _clear_caches()


@pytest.fixture
def env(make_env) -> Env:
    return make_env()
