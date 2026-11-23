"""Main-graph nodes (spec 5.2, 7, 8, 9). Factories close over their dependencies."""

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from app.flywheel.service import Flywheel
from app.graph.intent import Classifier
from app.graph.refund import verdict_label
from app.graph.resolve import Resolver, format_history, history_window
from app.graph.state import OTHER, TurnState, emit, route_by_intent, visit
from app.knowledge.citations import number_evidence
from app.knowledge.pipeline import RetrievalPipeline
from app.knowledge.snapshot import build_snapshot
from app.prompts.scripts import COMPLAINT_REPLY, FALLBACK_REPLY, OTHER_REPLY, chitchat_reply
from app.repositories.messages import LowConfidenceRow, MessageRepository
from app.services.faq_turn import LOW_CONF, low_conf_reason

logger = logging.getLogger("app.graph")

Node = Callable[..., Awaitable[dict]]
TICKET_DESCRIPTION_MAX = 1000
# Scripted replies offer the human / ticket pair only (the "refund" option belongs to the refund flow).
SCRIPT_OPTIONS = ["human", "ticket"]
# The agent subgraph's LLM node: its presence in `trace` means the turn went through `agent`.
AGENT_MARKER = "agent_llm"


def _summary(state: TurnState) -> str | None:
    context = state.get("context")
    return context["summary"] if context is not None else None


def make_resolve_reference(resolver: Resolver, history_turns: int) -> Node:
    async def resolve_reference(state: TurnState) -> dict:
        trace = visit(state, "resolve_reference")
        # The layered view from prepare_context (ch07 spec 6.3): the last turns of layer 2 (rendered) + layer 1,
        # plus the summary line. Without a context (node used alone) the raw checkpointed history is used.
        context = state.get("context")
        source = [*context["layer2"], *context["layer1"]] if context is not None else state.get("messages", [])
        window = history_window(source, history_turns)
        resolved, error = await resolver(state["user_message"], format_history(window, _summary(state)))
        if error is not None:
            logger.info("resolve_error=%s conversation=%s", error, state["conversation_id"])
        return {
            **trace,
            "resolved_message": resolved,
            "resolve_error": error,
            "history_window": window,
        }

    return resolve_reference


def make_classify_intent(classifier: Classifier) -> Node:
    async def classify_intent(state: TurnState) -> dict:
        trace = visit(state, "classify_intent")
        decision = await classifier(
            state["resolved_message"], format_history(state["history_window"], _summary(state))
        )
        if decision.error is not None:
            logger.info("intent_error=%s conversation=%s", decision.error, state["conversation_id"])
        return {
            **trace,
            "intent": decision.intent,
            "intent_confidence": decision.confidence,
            "intent_error": decision.error,
            "intent_model": decision.model,
        }

    return classify_intent


async def route(state: TurnState) -> dict:
    trace = visit(state, "route")
    chosen = route_by_intent(state)
    logger.info("route=%s intent=%s conversation=%s", chosen, state["intent"], state["conversation_id"])
    return {**trace, "route": chosen}


def make_retrieve(pipeline: RetrievalPipeline, snapshot_top_n: int) -> Node:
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
            "retrieval_snapshot": build_snapshot(result, snapshot_top_n),
            "evidence_confidence": result.confidence.value if result.confidence is not None else None,
        }

    return retrieve


def make_confidence_gate(pipeline: RetrievalPipeline) -> Node:
    async def confidence_gate(state: TurnState) -> dict:
        trace = visit(state, "confidence_gate")
        if state["retrieval_status"] == "sufficient":
            return {**trace, "gate": "strong"}
        snapshot = state["retrieval_snapshot"]
        reason = low_conf_reason(
            {
                "standard_question": state["standard_question"],
                "top_score": state["top_score"],
                "threshold": pipeline.min_rerank_score,
            },
            confidence=snapshot["confidence"] if snapshot else None,
        )
        row = {"raw_question": state["user_message"], "source": LOW_CONF, "reason": reason, "retrieved_chunks": snapshot}
        return {**trace, "gate": "weak", "low_confidence": [*state["low_confidence"], row]}

    return confidence_gate


def _scripted(state: TurnState, node: str, reply: str, ticket_type: str | None) -> dict:
    trace = visit(state, node)
    emit({"type": "delta", "text": reply})
    update: dict[str, Any] = {**trace, "turn_messages": [*state["turn_messages"], AIMessage(reply)]}
    if ticket_type is not None:
        update["human_options"] = list(SCRIPT_OPTIONS)
        update["ticket_draft"] = {
            "ticket_type": ticket_type,
            "description": state["user_message"][:TICKET_DESCRIPTION_MAX],
        }
    return update


async def escalate(state: TurnState) -> dict:
    return _scripted(state, "escalate", COMPLAINT_REPLY, "complaint")


async def fallback_reply(state: TurnState) -> dict:
    return _scripted(state, "fallback_reply", FALLBACK_REPLY, "inquiry")


def make_fallback_script(shop_name: str, agent_name: str) -> Node:
    chitchat = chitchat_reply(shop_name, agent_name)

    async def fallback_script(state: TurnState) -> dict:
        reply = OTHER_REPLY if state["intent"] == OTHER else chitchat
        return _scripted(state, "fallback_script", reply, None)

    return fallback_script


def make_log_turn(messages: MessageRepository, flywheel: Flywheel | None = None) -> Node:
    async def log_turn(state: TurnState, config: RunnableConfig) -> dict:
        trace = visit(state, "log_turn")["trace"]
        turn_ids = await messages.append_turn(
            state["conversation_id"],
            state["turn_messages"],
            low_confidence=[LowConfidenceRow(**row) for row in state["low_confidence"]],
        )
        # Background normalize + dedup of this turn's pool rows; never delays the reply.
        if flywheel is not None and turn_ids.pool:
            flywheel.schedule(turn_ids.pool)
        # Emit only after the history write: a failed write must never show options.
        if state["citations"] and AGENT_MARKER in trace and not state["self_check_refused"]:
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
            "turn conversation=%s intent=%s confidence=%s intent_error=%s resolve_error=%s intent_model=%s "
            "route=%s trace=%s gate=%s top_score=%s order_lookup=%s queries=%s verdict=%s agent_steps=%s "
            "agent_tokens=%s stop_reason=%s tools=%s options=%s latency_ms=%s",
            state["conversation_id"],
            state["intent"],
            f"{state['intent_confidence']:.2f}" if state["intent_confidence"] is not None else None,
            state["intent_error"],
            state["resolve_error"],
            state["intent_model"],
            state["route"],
            ">".join(trace),
            state["gate"],
            f"{top_score:.4f}" if top_score is not None else None,
            state["order_lookup"],
            len(state["queries"]),
            verdict_label(state),
            state["agent_steps"],
            state["agent_tokens"],
            state["stop_reason"],
            ",".join(tools),
            ",".join(state["human_options"]),
            latency_ms,
        )
        # add_messages appends and merges by id: persisted messages are stamped with their MySQL row id, the
        # rest (tool steps) get a uuid from the reducer.
        ids = turn_ids.messages
        stamped = [
            m.model_copy(update={"id": str(ids[i])}) if i in ids else m for i, m in enumerate(state["turn_messages"])
        ]
        # The last persisted assistant message is the one a thumbs-down names.
        assistant_ids = [i for i in ids if isinstance(state["turn_messages"][i], AIMessage)]
        return {
            "messages": stamped,
            "trace": trace,
            "turn_message_id": ids[max(assistant_ids)] if assistant_ids else None,
            "turn_pool_ids": list(turn_ids.pool),
        }

    return log_turn
