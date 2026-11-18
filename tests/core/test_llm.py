import pytest

from app.core.config import Settings
from app.core.llm import get_chat_model

ENV_VARS = [
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_API_KEY",
    "LLM_TEMPERATURE",
    "LLM_TIMEOUT",
    "LLM_EXTRA_BODY",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def make_settings() -> Settings:
    return Settings(llm_api_key="sk-test", _env_file=None)


def test_factory_uses_settings():
    model = get_chat_model(make_settings())
    assert model.model_name == "deepseek-chat"
    assert model.openai_api_base == "https://api.deepseek.com"
    assert model.temperature == 0.3
    assert model.request_timeout == 60
    assert model.openai_api_key.get_secret_value() == "sk-test"


def test_temperature_override():
    model = get_chat_model(make_settings(), temperature=0)
    assert model.temperature == 0


def test_extra_body_default_empty():
    assert not get_chat_model(make_settings()).extra_body


def test_extra_body_passthrough():
    body = {"thinking": {"type": "disabled"}}
    settings = Settings(llm_api_key="sk-test", llm_extra_body=body, _env_file=None)
    assert get_chat_model(settings).extra_body == body


def test_stream_usage_default_off_and_passthrough():
    assert not get_chat_model(make_settings()).stream_usage
    assert get_chat_model(make_settings(), stream_usage=True).stream_usage is True
