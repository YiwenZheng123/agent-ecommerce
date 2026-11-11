import json
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app.api.deps import get_chat_service, get_extract_service, get_session_store
from app.core.config import get_settings
from app.memory.store import InMemorySessionStore
from app.prompts.customer_service import build_chat_prompt
from app.schemas.extraction import AfterSalesTicket, RequestType
from app.services.chat_service import ChatService
from app.services.extract_service import ExtractService
from tests.fakes import ScriptedChatModel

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
    model: ScriptedChatModel
    store: InMemorySessionStore


def _clear_caches() -> None:
    get_settings.cache_clear()
    get_session_store.cache_clear()
    get_chat_service.cache_clear()
    get_extract_service.cache_clear()


@pytest.fixture
def make_env(monkeypatch, tmp_path):
    """Factory: build an app wired to fakes (never reads the real .env)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    _clear_caches()

    def _make(chunks=("Hel", "lo"), fail_after=None, extract_chain=None) -> Env:
        from app.main import create_app  # lazy: module-level app needs the key

        app = create_app()
        model = ScriptedChatModel(chunks=list(chunks), fail_after=fail_after)
        store = InMemorySessionStore()
        service = ChatService(
            model, store, build_chat_prompt("Acme Store", "Ava"), 2000
        )
        extract = ExtractService(
            extract_chain or RunnableLambda(lambda _: TICKET)
        )
        app.dependency_overrides[get_chat_service] = lambda: service
        app.dependency_overrides[get_extract_service] = lambda: extract
        return Env(TestClient(app), model, store)

    yield _make
    _clear_caches()


@pytest.fixture
def env(make_env) -> Env:
    return make_env()
