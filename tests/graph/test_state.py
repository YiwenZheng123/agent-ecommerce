import logging
from typing import get_type_hints

import pytest
from langchain_core.messages import HumanMessage

from app.graph.state import INTENTS, OTHER, ROUTE_OF, TurnState, route_by_intent, turn_input, visit
from app.prompts.scripts import (
    COMPLAINT_REPLY,
    FALLBACK_REPLY,
    HUMAN_OPTIONS_ORDER,
    OTHER_REPLY,
    chitchat_reply,
)

INPUT_KEYS = {
    "messages",
    "conversation_id",
    "user_id",
    "user_message",
}


def _input():
    return turn_input(7, "u1", "hello")


def test_turn_input_resets_every_per_turn_field():
    out = _input()
    for key in set(TurnState.__annotations__) - INPUT_KEYS:
        assert key in out, key
    assert out["retrieval_status"] is None
    assert "evidence" not in TurnState.__annotations__
    assert out["trace"] == [] and out["citations"] == []
    assert out["turn_messages"] == [HumanMessage("hello")]
    assert out["top_score"] is None and out["gate"] is None
    assert out["agent_steps"] == 0 and out["agent_tokens"] == 0


def test_turn_input_carries_inputs():
    out = _input()
    assert out["conversation_id"] == 7
    assert out["user_id"] == "u1"
    assert out["user_message"] == "hello"
    assert "prev_ai_message" not in TurnState.__annotations__


def test_turn_input_new_ch06_defaults():
    out = _input()
    assert out["history_window"] == [] and out["queries"] == []
    for key in (
        "intent_confidence",
        "intent_error",
        "resolve_error",
        "order_id",
        "order",
        "order_lookup",
        "refund_verdict",
        "refund_draft",
    ):
        assert out[key] is None, key


def test_turn_input_has_no_messages_key():
    assert "messages" not in _input()


def test_messages_uses_add_messages_reducer_and_is_the_only_reducer():
    from langgraph.graph.message import add_messages

    hints = get_type_hints(TurnState, include_extras=True)
    assert {k for k, t in hints.items() if hasattr(t, "__metadata__")} == {"messages"}
    assert hints["messages"].__metadata__ == (add_messages,)


def test_turn_input_resets_context():
    assert "context" in TurnState.__annotations__
    assert _input()["context"] is None


def test_route_of_covers_every_intent_once():
    assert set(ROUTE_OF) == set(INTENTS)
    assert len(INTENTS) == 9 and OTHER == "other"
    assert set(ROUTE_OF.values()) == {"knowledge", "refund_flow", "business", "fallback_script", "escalate"}
    assert ROUTE_OF == {
        "product_inquiry": "knowledge",
        "refund_return": "refund_flow",
        "after_sales": "refund_flow",
        "logistics": "business",
        "order": "business",
        "human": "business",
        "chitchat": "fallback_script",
        "other": "fallback_script",
        "complaint": "escalate",
    }


@pytest.mark.parametrize("intent", INTENTS)
def test_route_by_intent_reads_route_of(intent):
    assert route_by_intent({"intent": intent}) == ROUTE_OF[intent]


def test_visit_appends_trace_and_logs(caplog):
    state = {"trace": ["a"], "conversation_id": 3}
    with caplog.at_level(logging.INFO, logger="app.graph"):
        assert visit(state, "b") == {"trace": ["a", "b"]}
    assert "node=b conversation=3" in caplog.text
    assert state["trace"] == ["a"]


def test_scripts():
    text = chitchat_reply("Acme Store", "Ava")
    assert "I'm Ava" in text and "at Acme Store" in text
    assert "{" not in text
    assert COMPLAINT_REPLY.startswith("I'm really sorry")
    assert FALLBACK_REPLY.startswith("Sorry, I couldn't find")
    assert HUMAN_OPTIONS_ORDER == ("refund", "human", "ticket")
    assert OTHER_REPLY.startswith("Sorry, I'm not sure I understood that.")
