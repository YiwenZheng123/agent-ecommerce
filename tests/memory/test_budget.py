import logging

import pytest

from app.core.config import Settings
from app.memory.budget import Budget, compute_budget, self_check

DEMO = dict(
    model_context_window=18000,
    max_output_tokens=2000,
    max_user_input_tokens=2000,
    max_agent_steps=3,
    tool_result_max_tokens=1200,
    rerank_top_k=5,
)


def make(**overrides) -> Settings:
    return Settings(_env_file=None, llm_api_key="sk-test", **{**DEMO, **overrides})


def default_settings(**overrides) -> Settings:
    return Settings(_env_file=None, llm_api_key="sk-test", **overrides)


def test_demo_budget():
    b = compute_budget(make())
    assert (b.fixed, b.turn_peak, b.available, b.history, b.layer1, b.layer2) == (
        7300, 5600, 5100, 5100, 3570, 1530,
    )


def test_default_budget():
    b = compute_budget(default_settings())
    assert (b.available, b.history, b.layer1, b.layer2) == (47450, 47450, 33215, 14235)


def test_steady_caps_history():
    b = compute_budget(default_settings(history_target_turns=1))
    assert b.steady == 4000
    assert b.history == 4000


def test_window_too_small_clamps_to_zero():
    b = compute_budget(make(model_context_window=10000))
    assert b.available < 0
    assert b.history == 0
    assert b.layer1 == 0 and b.layer2 == 0


def test_self_check_errors_when_one_turn_does_not_fit(caplog):
    s = make(model_context_window=10000)
    with caplog.at_level(logging.INFO, logger="app"):
        self_check(compute_budget(s), s, None)
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert errors and "上下文预算不足" in errors[0].getMessage()


def test_self_check_warns_on_estimate_drift(caplog):
    s = make()
    with caplog.at_level(logging.INFO, logger="app"):
        self_check(compute_budget(s), s, 4000)  # est 2500, measured 4000: +60%
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_self_check_logs_info_with_three_numbers(caplog):
    s = make()
    with caplog.at_level(logging.INFO, logger="app"):
        self_check(compute_budget(s), s, 2500)
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert any("budget self-check" in m and "5100" in m and "3570" in m and "1530" in m for m in infos)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
