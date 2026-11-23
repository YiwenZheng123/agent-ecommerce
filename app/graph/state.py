import logging
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.config import get_stream_writer
from langgraph.graph.message import add_messages

logger = logging.getLogger("app.graph")

INTENTS: tuple[str, ...] = (
    "logistics",
    "order",
    "product_inquiry",
    "refund_return",
    "after_sales",
    "complaint",
    "human",
    "chitchat",
    "other",
)
OTHER = "other"

# The only intent -> exit table (spec 4.2): five exits.
ROUTE_OF: dict[str, str] = {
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


class TurnState(TypedDict):
    # Persisted across turns by the checkpointer; log_turn appends this turn's messages (add_messages merges
    # by id: persisted messages carry their MySQL row id as a numeric string).
    messages: Annotated[list[AnyMessage], add_messages]
    # Per-turn inputs.
    conversation_id: int
    user_id: str
    user_message: str
    # Per-turn products, reset by turn_input at every turn.
    resolved_message: str
    intent: str
    route: str
    citations: list[dict]
    standard_question: str
    top_score: float | None
    retrieval_status: str | None
    gate: str | None
    human_options: list[str]
    ticket_draft: dict | None
    agent_steps: int
    agent_tokens: int
    stop_reason: str | None
    trace: list[str]
    turn_messages: list[AnyMessage]
    low_confidence: list[dict]
    intent_confidence: float | None
    intent_error: str | None
    intent_model: str | None
    resolve_error: str | None
    history_window: list[dict]
    order_id: str | None
    order: dict | None
    order_lookup: str | None
    queries: list[str]
    refund_verdict: dict | None
    refund_draft: dict | None
    context: dict | None
    retrieval_snapshot: dict | None
    evidence_confidence: float | None
    self_check_refused: dict | None
    turn_message_id: int | None
    turn_pool_ids: list[int]
    turn_trace_id: str | None  # Langfuse trace id of the run that finished the turn (ch09)


def turn_input(conversation_id: int, user_id: str, user_message: str) -> dict:
    """Turn inputs plus defaults for every per-turn field (no `messages`)."""
    return {
        "conversation_id": conversation_id,
        "user_id": user_id,
        "user_message": user_message,
        "resolved_message": "",
        "intent": "",
        "route": "",
        "citations": [],
        "standard_question": "",
        "top_score": None,
        "retrieval_status": None,
        "gate": None,
        "human_options": [],
        "ticket_draft": None,
        "agent_steps": 0,
        "agent_tokens": 0,
        "stop_reason": None,
        "trace": [],
        "turn_messages": [HumanMessage(user_message)],
        "low_confidence": [],
        "intent_confidence": None,
        "intent_error": None,
        "intent_model": None,
        "resolve_error": None,
        "history_window": [],
        "order_id": None,
        "order": None,
        "order_lookup": None,
        "queries": [],
        "refund_verdict": None,
        "refund_draft": None,
        "context": None,
        "retrieval_snapshot": None,
        "evidence_confidence": None,
        "self_check_refused": None,
        "turn_message_id": None,
        "turn_pool_ids": [],
        "turn_trace_id": None,
    }


def route_by_intent(state: TurnState) -> str:
    return ROUTE_OF[state["intent"]]


def visit(state: TurnState, node: str) -> dict:
    logger.info("node=%s conversation=%s", node, state.get("conversation_id"))
    return {"trace": [*state["trace"], node]}


def emit(event: dict) -> None:
    """Send a custom stream event: delta / tool / citations / options."""
    get_stream_writer()(event)
