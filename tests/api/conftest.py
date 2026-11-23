import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app.api.deps import (
    get_chat_service,
    get_conversation_repository,
    get_embedder,
    get_engine,
    get_extract_service,
    get_flywheel,
    get_graph_runner,
    get_knowledge_service,
    get_pipeline,
    get_registry,
    get_reranker,
    get_rewriter,
    get_session_factory,
    get_synonyms,
    get_tracing,
    get_vector_store,
)
from app.core.config import get_settings
from app.graph.runner import GraphEvent
from app.observability.langfuse import Tracing
from app.repositories.conversations import ConversationRepository
from app.schemas.extraction import AfterSalesTicket, RequestType
from app.services.chat_service import TextDelta
from app.services.extract_service import ExtractService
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
class FakeGraphRunner:
    """Stands in for GraphRunner in API tests: replays scripted events, optionally raises after them."""

    events: list[GraphEvent]
    fail: Exception | None = None
    calls: list[tuple[int, str, str]] = field(default_factory=list)
    picker: dict | None = None  # what pending_picker reports (the order-picker interrupt value)
    resume_events: list[GraphEvent] = field(default_factory=list)
    resume_fail: Exception | None = None
    resume_calls: list[tuple[int, str | None, str]] = field(default_factory=list)
    snapshot: dict | None = None  # what snapshot_for_message reports (the turn's retrieval snapshot)
    snapshot_calls: list[tuple[int, int]] = field(default_factory=list)
    trace_id: str | None = None  # what trace_for_message reports (the turn's Langfuse trace id)

    async def trace_for_message(self, conversation_id: int, message_id: int) -> str | None:
        return self.trace_id

    async def snapshot_for_message(self, conversation_id: int, message_id: int) -> dict | None:
        self.snapshot_calls.append((conversation_id, message_id))
        return self.snapshot

    async def stream_turn(self, conversation_id: int, message: str, *, user_id: str) -> AsyncIterator[GraphEvent]:
        self.calls.append((conversation_id, message, user_id))
        for event in self.events:
            yield event
        if self.fail is not None:
            raise self.fail

    async def pending_picker(self, conversation_id: int) -> dict | None:
        return self.picker

    async def resume_turn(
        self, conversation_id: int, order_id: str | None, *, user_id: str
    ) -> AsyncIterator[GraphEvent]:
        self.resume_calls.append((conversation_id, order_id, user_id))
        if self.resume_fail is not None:
            raise self.resume_fail
        for event in self.resume_events:
            yield event


@dataclass
class Env:
    client: TestClient
    runner: FakeGraphRunner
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
    get_flywheel.cache_clear()
    get_tracing.cache_clear()


@pytest.fixture
def make_env(monkeypatch, tmp_path, session_factory):
    """Factory: build an app wired to fakes (never reads the real .env)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("KB_PRELOAD", "false")  # never load BGE-M3 in API tests
    _clear_caches()

    def _make(events=None, fail=None, extract_chain=None) -> Env:
        from app.main import create_app  # lazy: module-level app needs the key

        app = create_app()
        if events is None:
            events = [TextDelta("Hel"), TextDelta("lo")]
        runner = FakeGraphRunner(events=events, fail=fail)
        pipeline = make_fake_pipeline(session_factory)
        extract = ExtractService(extract_chain or RunnableLambda(lambda _: TICKET))
        app.dependency_overrides[get_session_factory] = lambda: session_factory
        app.dependency_overrides[get_conversation_repository] = (
            lambda: ConversationRepository(session_factory)
        )
        app.dependency_overrides[get_pipeline] = lambda: pipeline
        app.dependency_overrides[get_graph_runner] = lambda: runner
        app.dependency_overrides[get_extract_service] = lambda: extract
        app.dependency_overrides[get_flywheel] = lambda: None  # never build BGE-M3 / an LLM client in API tests
        app.dependency_overrides[get_tracing] = Tracing  # tracing off: never talk to Langfuse in API tests
        return Env(TestClient(app), runner, session_factory)

    yield _make
    _clear_caches()


@pytest.fixture
def env(make_env) -> Env:
    return make_env()
