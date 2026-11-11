import pytest
from pydantic import ValidationError

from app.core.config import Settings

ENV_VARS = [
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_API_KEY",
    "LLM_TEMPERATURE",
    "LLM_TIMEOUT",
    "LLM_STRUCTURED_OUTPUT_METHOD",
    "HISTORY_TOKEN_BUDGET",
    "SHOP_NAME",
    "AGENT_NAME",
    "LLM_EXTRA_BODY",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults_with_only_api_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    s = Settings(_env_file=None)
    assert s.llm_base_url == "https://api.deepseek.com"
    assert s.llm_model == "deepseek-chat"
    assert s.history_token_budget == 2000
    assert s.llm_structured_output_method == "function_calling"
    assert s.llm_api_key.get_secret_value() == "sk-test"


def test_missing_api_key_raises():
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    monkeypatch.setenv("HISTORY_TOKEN_BUDGET", "500")
    s = Settings(_env_file=None)
    assert s.llm_model == "gpt-4o"
    assert s.history_token_budget == 500


def test_api_key_not_in_repr(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    s = Settings(_env_file=None)
    assert "sk-test" not in repr(s)


def test_extra_body_default_none(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    assert Settings(_env_file=None).llm_extra_body is None


def test_extra_body_parsed_from_json_env(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_EXTRA_BODY", '{"thinking": {"type": "disabled"}}')
    s = Settings(_env_file=None)
    assert s.llm_extra_body == {"thinking": {"type": "disabled"}}
