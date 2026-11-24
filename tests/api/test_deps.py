import asyncio
import logging
import time

from langchain_core.messages import AIMessage, HumanMessage

from app.api.deps import agent_token_budget
from app.core.config import Settings
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository


def test_token_budget_default_derived(monkeypatch):
    monkeypatch.delenv("AGENT_TOKEN_BUDGET", raising=False)
    settings = Settings(llm_api_key="sk-test", max_agent_steps=4, model_context_window=18000, _env_file=None)
    assert settings.agent_token_budget is None
    assert agent_token_budget(settings) == 4 * 18000


def test_token_budget_explicit_wins():
    settings = Settings(llm_api_key="sk-test", agent_token_budget=1234, _env_file=None)
    assert agent_token_budget(settings) == 1234


class _NeverLoaded:
    """Stands in for BgeM3Embedder: constructing it means the model would have been loaded."""

    dim = 1024
    built = 0

    def __init__(self, *args, **kwargs) -> None:
        type(self).built += 1


async def test_lifespan_builds_the_singletons_once_and_deps_share_them(make_env, monkeypatch):
    """Cold start: the lifespan builds the flywheel (one lock, one task set), the tracing and the eval scheduler
    before any request, so concurrent first requests cannot build a second one. BGE-M3 still loads on first use."""
    import app.api.deps as deps

    built = []
    real = deps.Flywheel

    def counting_flywheel(*args, **kwargs):
        time.sleep(0.05)  # widens the window two concurrent cold-start resolutions would race in
        built.append(real(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(deps, "Flywheel", counting_flywheel)
    monkeypatch.setattr(deps, "BgeM3Embedder", _NeverLoaded)
    _NeverLoaded.built = 0
    env = make_env()
    del env.client.app.dependency_overrides[deps.get_flywheel]
    with env.client:
        assert deps.get_tracing.cache_info().currsize == 1
        assert deps.get_eval_scheduler.cache_info().currsize == 1
        first, second = await asyncio.gather(
            asyncio.to_thread(deps.get_flywheel), asyncio.to_thread(deps.get_flywheel)
        )
    assert len(built) == 1 and first is second is built[0]
    assert _NeverLoaded.built == 0


async def test_flywheel_construction_failure_is_non_fatal(make_env, monkeypatch, caplog):
    import app.api.deps as deps

    def broken(*args, **kwargs):
        raise RuntimeError("secret config detail")

    monkeypatch.setattr(deps, "build_normalizer", broken)
    env = make_env()
    del env.client.app.dependency_overrides[deps.get_flywheel]
    with caplog.at_level(logging.WARNING, logger="app.api.deps"), env.client:
        assert deps.get_flywheel() is None
        chat = env.client.post("/api/chat/stream", json={"conversation_id": None, "user_id": "u1", "message": "Hi"})
        assert chat.status_code == 200
        cid = await ConversationRepository(env.session_factory).create("alice")
        ids = await MessageRepository(env.session_factory).append_turn(cid, [HumanMessage("q"), AIMessage("a")])
        feedback = env.client.post(
            f"/api/conversations/{cid}/feedback", json={"user_id": "alice", "message_id": ids.messages[1], "rating": "down"}
        )
    assert feedback.status_code == 200 and feedback.json()["pooled"] is True
    assert "flywheel disabled" in caplog.text and "RuntimeError" in caplog.text
    assert "secret config detail" not in caplog.text

