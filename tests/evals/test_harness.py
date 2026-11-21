from app.core.config import Settings
from app.memory.budget import compute_budget
from evals.harness import build_eval_stack


async def test_eval_chat_service_uses_derived_history_budget():
    """Spec 5.5: the ch01 ChatService takes Budget.history in evals too, as in production (deps.get_chat_service)."""
    settings = Settings(llm_api_key="sk-test", _env_file=None, model_context_window=18000, max_agent_steps=3, rerank_top_k=5)
    service, _, _ = await build_eval_stack(settings)
    assert service._budget == compute_budget(settings).history == 5100
