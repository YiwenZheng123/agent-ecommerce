import importlib
from functools import lru_cache

import pytest
from pydantic import ValidationError

from app.core.config import get_settings
from tests.knowledge.fakes import FakeReranker, FakeVectorStore


def test_health_ok(env):
    response = env.client.get("/health")
    assert response.status_code == 200
    # The vector store was never created in this process -> "not_loaded"; status stays "ok".
    assert response.json() == {"status": "ok", "knowledge": "not_loaded"}


def _patch_store(monkeypatch, store, *, reranker_loaded: bool = True) -> None:
    import app.api.routes.health as health_module

    @lru_cache
    def fake_get_vector_store():
        return store

    @lru_cache
    def fake_get_reranker():
        return FakeReranker()

    fake_get_vector_store()  # created once, as get_pipeline() would do in production
    if reranker_loaded:
        fake_get_reranker()
    monkeypatch.setattr(health_module, "get_vector_store", fake_get_vector_store)
    monkeypatch.setattr(health_module, "get_reranker", fake_get_reranker)


def test_health_knowledge_ok(env, monkeypatch):
    store = FakeVectorStore()
    store.vectors[1] = [1.0]
    _patch_store(monkeypatch, store)
    assert env.client.get("/health").json() == {"status": "ok", "knowledge": "ok"}


def test_health_knowledge_empty_keeps_status_ok(env, monkeypatch):
    # Reachable but no vectors (collection missing or never vectorized): query_faq would find nothing.
    _patch_store(monkeypatch, FakeVectorStore())
    response = env.client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "knowledge": "empty"}


async def test_startup_warns_when_knowledge_store_is_empty(caplog):
    from app.api.routes.health import warn_if_knowledge_empty

    store = FakeVectorStore()
    with caplog.at_level("WARNING", logger="app.api.routes.health"):
        await warn_if_knowledge_empty(store)
    assert "knowledge base is empty" in caplog.text
    assert "make kb-build" in caplog.text and "make kb-vectorize" in caplog.text

    caplog.clear()
    store.vectors[1] = [1.0]
    with caplog.at_level("WARNING", logger="app.api.routes.health"):
        await warn_if_knowledge_empty(store)
    assert caplog.text == ""

    store.fail = True  # unreachable: /health and query_faq report it; startup stays quiet and never fails
    with caplog.at_level("WARNING", logger="app.api.routes.health"):
        await warn_if_knowledge_empty(store)


def test_health_knowledge_unavailable_keeps_status_ok(env, monkeypatch):
    store = FakeVectorStore()
    store.fail = True
    _patch_store(monkeypatch, store)
    response = env.client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "knowledge": "unavailable"}


def test_health_unavailable_on_outdated_schema(env, monkeypatch):
    # A ch03 collection (no BM25 field) is not usable by the hybrid pipeline: `make kb-rebuild` is needed.
    store = FakeVectorStore(schema_outdated=True)
    store.vectors[1] = [1.0]
    _patch_store(monkeypatch, store)
    response = env.client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "knowledge": "unavailable"}


def test_health_not_loaded_without_reranker(env, monkeypatch):
    store = FakeVectorStore()
    store.vectors[1] = [1.0]
    _patch_store(monkeypatch, store, reranker_loaded=False)
    assert env.client.get("/health").json() == {"status": "ok", "knowledge": "not_loaded"}


def test_create_app_fails_without_api_key(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    get_settings.cache_clear()
    # Importing app.main runs the module-level create_app(), so a key must be set.
    create_app = importlib.import_module("app.main").create_app

    monkeypatch.delenv("LLM_API_KEY")
    get_settings.cache_clear()
    try:
        with pytest.raises(ValidationError):
            create_app()
    finally:
        get_settings.cache_clear()
