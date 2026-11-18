"""Main-graph nodes (spec 5.2, 7, 8, 9). Factories close over their dependencies."""

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from app.graph.intent import Classifier
from app.graph.resolve import Resolver, history_window
from app.graph.state import ROUTE_OF, TurnState, emit, visit
from app.knowledge.citations import number_evidence
from app.knowledge.pipeline import RetrievalPipeline
from app.prompts.scripts import COMPLAINT_REPLY, FALLBACK_REPLY, HUMAN_OPTIONS_ORDER, chitchat_reply
from app.repositories.messages import LowConfidenceRow, MessageRepository
from app.services.faq_turn import LOW_CONF, low_conf_reason

logger = logging.getLogger("app.graph")

Node = Callable[..., Awaitable[dict]]
TICKET_DESCRIPTION_MAX = 1000
# The agent subgraph's LLM node: its presence in `trace` means the turn went through `agent`.
AGENT_MARKER = "agent_llm"


def make_resolve_reference(resolver: Resolver, history_turns: int) -> Node:
    async def resolve_reference(state: TurnState) -> dict:
        trace = visit(state, "resolve_reference")
        # turn_input carries no `messages`: a thread's first turn starts with an empty history.
        messages = state.get("messages", [])
        window = history_window(messages, history_turns)
        resolved, error = await resolver(state["user_message"], window)
        if error is not None:
            logger.info("resolve_error=%s conversation=%s", error, state["conversation_id"])
        return {
            **trace,
            "resolved_message": resolved,
            "resolve_error": error,
            "history_window": window,
            "messages": messages,
        }

    return resolve_reference


def make_classify_intent(classifier: Classifier) -> Node:
    async def classify_intent(state: TurnState) -> dict:
        trace = visit(state, "classify_intent")
        intent = await classifier(state["resolved_message"], "")
        return {**trace, "intent": intent}

    return classify_intent


async def route(state: TurnState) -> dict:
    trace = visit(state, "route")
    chosen = ROUTE_OF[state["intent"]]
    logger.info("route=%s intent=%s conversation=%s", chosen, state["intent"], state["conversation_id"])
    return {**trace, "route": chosen}


def make_retrieve(pipeline: RetrievalPipeline) -> Node:
    async def retrieve(state: TurnState) -> dict:
        trace = visit(state, "retrieve")
        # Backend failures propagate: an outage is an error event, never the low-confidence pool (spec 7).
        result = await pipeline.run(state["resolved_message"], rewrite=state["resolve_error"] is not None)
        sufficient = result.status == "sufficient"
        return {
            **trace,
            "retrieval_status": result.status,
            "citations": [c.to_dict() for c in number_evidence(result.items)] if sufficient else [],
            "standard_question": result.standard_question,
            "top_score": result.top_score,
        }

    return retrieve


def make_confidence_gate(pipeline: RetrievalPipeline) -> Node:
    async def confidence_gate(state: TurnState) -> dict:
        trace = visit(state, "confidence_gate")
        if state["retrieval_status"] == "sufficient":
            return {**trace, "gate": "strong"}
        reason = low_conf_reason(
            {
                "standard_question": state["standard_question"],
                "top_score": state["top_score"],
                "threshold": pipeline.min_rerank_score,
            }
        )
        row = {"raw_question": state["user_message"], "source": LOW_CONF, "reason": reason}
        return {**trace, "gate": "weak", "low_confidence": [*state["low_confidence"], row]}

    return confidence_gate


def _scripted(state: TurnState, node: str, reply: str, ticket_type: str | None) -> dict:
    trace = visit(state, node)
    emit({"type": "delta", "text": reply})
    update: dict[str, Any] = {**trace, "turn_messages": [*state["turn_messages"], AIMessage(reply)]}
    if ticket_type is not None:
        update["human_options"] = list(HUMAN_OPTIONS_ORDER)
        update["ticket_draft"] = {
            "ticket_type": ticket_type,
            "description": state["user_message"][:TICKET_DESCRIPTION_MAX],
        }
    return update


async def complaint_reply(state: TurnState) -> dict:
    return _scripted(state, "complaint_reply", COMPLAINT_REPLY, "complaint")


async def fallback_reply(state: TurnState) -> dict:
    return _scripted(state, "fallback_reply", FALLBACK_REPLY, "inquiry")


def make_chitchat_reply(shop_name: str, agent_name: str) -> Node:
    reply = chitchat_reply(shop_name, agent_name)

    async def chitchat(state: TurnState) -> dict:
        return _scripted(state, "chitchat_reply", reply, None)

    return chitchat


def make_log_turn(messages: MessageRepository) -> Node:
    async def log_turn(state: TurnState, config: RunnableConfig) -> dict:
        trace = visit(state, "log_turn")["trace"]
        await messages.append_turn(
            state["conversation_id"],
            state["turn_messages"],
            low_confidence=[LowConfidenceRow(**row) for row in state["low_confidence"]],
        )
        # Emit only after the history write: a failed write must never show options.
        if state["citations"] and AGENT_MARKER in trace:
            emit({"type": "citations", "items": state["citations"]})
        if state["human_options"]:
            emit({"type": "options", "options": state["human_options"]})

        started = (config.get("configurable") or {}).get("turn_started")
        latency_ms = int((time.monotonic() - started) * 1000) if started is not None else -1
        tools = [
            call["name"] for m in state["turn_messages"] if isinstance(m, AIMessage) for call in m.tool_calls
        ]
        top_score = state["top_score"]
        # Never log user text or tool results (they may contain phone numbers).
        logger.info(
            "turn conversation=%s intent=%s route=%s trace=%s gate=%s top_score=%s agent_steps=%s "
            "agent_tokens=%s stop_reason=%s tools=%s options=%s latency_ms=%s",
            state["conversation_id"],
            state["intent"],
            state["route"],
            ">".join(trace),
            state["gate"],
            f"{top_score:.4f}" if top_score is not None else None,
            state["agent_steps"],
            state["agent_tokens"],
            state["stop_reason"],
            ",".join(tools),
            ",".join(state["human_options"]),
            latency_ms,
        )
        return {"messages": [*state["messages"], *state["turn_messages"]], "trace": trace}

    return log_turn
