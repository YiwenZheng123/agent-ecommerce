"""History budget derived from the model window (spec 5.1) and its startup self-check (spec 5.2)."""

import logging
from dataclasses import dataclass

from app.core.config import Settings

logger = logging.getLogger(__name__)

DRIFT_TOLERANCE = 0.2


@dataclass(frozen=True)
class Budget:
    fixed: int  # system prompt + tools, evidence, summary, output reserve, safety margin
    turn_peak: int  # current user input + worst-case tool results of one turn
    available: int  # window - fixed - turn_peak (may be negative)
    steady: int  # target turns x (X + Y)
    history: int  # max(0, min(steady, available))
    layer1: int
    layer2: int


def compute_budget(settings: Settings) -> Budget:
    fixed = (
        settings.system_prompt_tokens_est
        + settings.rerank_top_k * settings.evidence_tokens_per_item
        + settings.summary_inject_max_tokens
        + settings.max_output_tokens
        + settings.safety_margin_tokens
    )
    turn_peak = settings.max_user_input_tokens + settings.max_agent_steps * settings.tool_result_max_tokens
    available = settings.model_context_window - fixed - turn_peak
    steady = settings.history_target_turns * (settings.max_user_input_tokens + settings.max_output_tokens)
    history = max(0, min(steady, available))
    return Budget(
        fixed=fixed,
        turn_peak=turn_peak,
        available=available,
        steady=steady,
        history=history,
        layer1=int(history * 0.7),
        layer2=int(history * 0.3),
    )


def self_check(budget: Budget, settings: Settings, measured_system_tokens: int | None) -> None:
    """Log-only startup check; never blocks startup. Logs carry numbers only, no user text."""
    one_turn = settings.max_user_input_tokens + settings.max_output_tokens
    if budget.available < one_turn or budget.history == 0:
        logger.error("上下文预算不足：滑窗 %d < 一轮 X+Y %d", budget.history, one_turn)
    estimate = settings.system_prompt_tokens_est
    if measured_system_tokens is not None and estimate > 0:
        drift = abs(measured_system_tokens - estimate) / estimate
        if drift > DRIFT_TOLERANCE:
            logger.warning(
                "budget self-check: system prompt + tools measured %d tokens vs SYSTEM_PROMPT_TOKENS_EST %d (%.0f%% off)",
                measured_system_tokens,
                estimate,
                drift * 100,
            )
    logger.info(
        "budget self-check window=%d fixed=%d turn_peak=%d available=%d steady=%d history=%d layer1=%d layer2=%d",
        settings.model_context_window,
        budget.fixed,
        budget.turn_peak,
        budget.available,
        budget.steady,
        budget.history,
        budget.layer1,
        budget.layer2,
    )
