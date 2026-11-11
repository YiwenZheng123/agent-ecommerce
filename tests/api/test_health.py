import pytest
from pydantic import ValidationError

from app.core.config import get_settings


def test_health_ok(env):
    response = env.client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_app_fails_without_api_key(monkeypatch, tmp_path):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    from app.main import create_app  # lazy: module-level app needs the key

    try:
        with pytest.raises(ValidationError):
            create_app()
    finally:
        get_settings.cache_clear()
