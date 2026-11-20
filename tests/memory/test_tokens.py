from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.messages.utils import count_tokens_approximately

from app.memory import tokens


@pytest.fixture(autouse=True)
def restore_divisor():
    # Every test here sets its divisor explicitly; restore whatever was configured before (not a hard-coded value).
    before = tokens._chars_per_token
    yield
    tokens.configure(before)


def test_count_text_tokens_uses_configured_divisor():
    tokens.configure(1.0)
    assert tokens.count_text_tokens("你好世界") == 4
    tokens.configure(4.0)
    assert tokens.count_text_tokens("你好世界") == 1


def test_count_tokens_matches_text_plus_overhead():
    tokens.configure(1.0)
    messages = [HumanMessage("你好世界")]
    assert tokens.count_tokens(messages) == count_tokens_approximately(messages, chars_per_token=1.0)


def test_no_direct_approximate_counter_in_app():
    app_dir = Path(__file__).resolve().parents[2] / "app"
    offenders = [
        str(p)
        for p in app_dir.rglob("*.py")
        if p.name != "tokens.py" or p.parent.name != "memory"
        if "count_tokens_approximately" in p.read_text(encoding="utf-8")
    ]
    assert offenders == []
