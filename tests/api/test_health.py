import importlib
from functools import lru_cache

import pytest
from pydantic import ValidationError

from app.core.config import get_settings
from tests.knowledge.fakes import FakeVectorStore


def test_health_ok(env):
    response = env.client.get("/health")
    assert response.status_code == 200
    # The vector store was never created in this process -> "not_loaded"; status stays "ok".
    assert response.json() == {"status": "ok", "knowledge": "not_loaded"}


def _patch_store(monkeypatch, store) -> None:
    import app.api.routes.health as health_module

    @lru_cache
    def fake_get_vector_store():
        return store

    fake_get_vector_store()  # created once, as get_retriever() would do in production
    monkeypatch.setattr(health_module, "get_vector_store", fake_get_vector_store)


def test_health_knowledge_ok(env, monkeypatch):
    _patch_store(monkeypatch, FakeVectorStore())
    assert env.client.get("/health").json() == {"status": "ok", "knowledge": "ok"}


def test_health_knowledge_unavailable_keeps_status_ok(env, monkeypatch):
    store = FakeVectorStore()
    store.fail = True
    _patch_store(monkeypatch, store)
    response = env.client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "knowledge": "unavailable"}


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
