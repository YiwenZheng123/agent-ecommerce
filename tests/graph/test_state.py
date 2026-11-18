import logging

from langchain_core.messages import HumanMessage

from app.graph.state import INTENTS, ROUTE_OF, UNKNOWN, TurnState, turn_input, visit
from app.prompts.scripts import (
    COMPLAINT_REPLY,
    FALLBACK_REPLY,
    HUMAN_OPTIONS_ORDER,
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


def test_state_has_no_reducers():
    assert all(
        not hasattr(t, "__metadata__") for t in TurnState.__annotations__.values()
    )


def test_route_of_covers_all_intents_and_unknown():
    assert set(ROUTE_OF) == set(INTENTS) | {"unknown"}
    assert UNKNOWN == "unknown"
    for i in ("product_inquiry", "refund_return"):
        assert ROUTE_OF[i] == "knowledge"
    for i in ("logistics", "order", "after_sales", "unknown"):
        assert ROUTE_OF[i] == "business"
    assert ROUTE_OF["complaint"] == "complaint"
    assert ROUTE_OF["chitchat"] == "chitchat"
    assert len(INTENTS) == 7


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
    assert HUMAN_OPTIONS_ORDER == ("human", "ticket")
