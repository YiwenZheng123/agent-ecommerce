from app.api.deps import agent_token_budget
from app.core.config import Settings


def test_token_budget_default_derived(monkeypatch):
    monkeypatch.delenv("AGENT_TOKEN_BUDGET", raising=False)
    settings = Settings(llm_api_key="sk-test", max_agent_steps=4, model_context_window=18000, _env_file=None)
    assert settings.agent_token_budget is None
    assert agent_token_budget(settings) == 4 * 18000


def test_token_budget_explicit_wins():
    settings = Settings(llm_api_key="sk-test", agent_token_budget=1234, _env_file=None)
    assert agent_token_budget(settings) == 1234
