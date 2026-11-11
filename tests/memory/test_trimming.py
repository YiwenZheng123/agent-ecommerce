from langchain_core.messages import AIMessage, HumanMessage

from app.memory.trimming import trim_history


def _pairs(n: int):
    out = []
    for i in range(1, n + 1):
        out += [HumanMessage(f"H{i}"), AIMessage(f"A{i}")]
    return out


def test_within_budget_keeps_all():
    history = _pairs(2)
    assert trim_history(history, 10, token_counter=len) == history


def test_over_budget_drops_oldest():
    history = _pairs(3)
    assert trim_history(history, 4, token_counter=len) == history[2:]


def test_result_starts_with_human():
    history = _pairs(3)
    result = trim_history(history, 3, token_counter=len)
    assert isinstance(result[0], HumanMessage)
    assert result == history[4:]


def test_empty_history():
    assert trim_history([], 10, token_counter=len) == []


def test_single_message_exceeds_budget():
    long = HumanMessage("x" * 20000)
    result = trim_history([long, AIMessage("ok")], 50)
    assert long not in result


def test_default_counter_is_approximate():
    history = _pairs(10)
    assert trim_history(history, 2000) == history
