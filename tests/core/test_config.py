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
    "DATABASE_URL",
    "TOOL_TIMEOUT_SECONDS",
    "TOOL_MAX_RETRIES",
    "TOOL_MAX_RESULTS",
    "TOOL_MAX_CALLS_PER_TURN",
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


def test_tool_and_db_defaults():
    s = Settings(llm_api_key="k", _env_file=None)
    assert s.database_url == (
        "mysql+aiomysql://cs:cs@127.0.0.1:3306/customer_service?charset=utf8mb4"
    )
    assert s.tool_timeout_seconds == 5
    assert s.tool_max_retries == 2
    assert s.tool_max_results == 10
    assert s.tool_max_calls_per_turn == 3


def test_tool_settings_validation(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("TOOL_MAX_RESULTS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
