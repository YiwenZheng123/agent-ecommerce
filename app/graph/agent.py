"""The main agent: a hand-written ReAct subgraph agent_llm <-> agent_tools (spec 6).

ch07 (spec 6.4): the model input is assembled from prepare_context's layered view in a fixed order —
system, layer 2, layer 1 (neutralized, trimmed to the layer-1 budget as a last guard), the customer's current
message, one materials message, this turn's ReAct steps. Exactly one SystemMessage (plus the refusal
instruction after the materials when the entry self-check refused the evidence); outputs are capped at
max_output_tokens; big tool results are truncated; every model call logs `model_ctx` (context shape only, no text) on `app.context`.
"""

import json
import logging
from typing import Annotated, Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, SystemMessage, ToolMessage, trim_messages
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator, model_validator
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.graph.state import TurnState, emit, visit
from app.memory.tokens import count_text_tokens, count_tokens
from app.prompts.agent import build_agent_prompt, evidence_text, materials_message, refund_text
from app.prompts.scripts import HUMAN_OPTIONS_ORDER
from app.services.chat_events import INVALID_ARGS, EmptyReplyError, has_tool_markup
from app.knowledge.self_check import SelfChecker
from app.services.faq_turn import SELF_CHECK, FaqCall, FaqOutcome, neutralize_history, refusal_instruction
from app.tools.registry import ToolContext, ToolRegistry, ToolResult

AGENT_TOOL_NAMES = ("query_order", "query_logistics", "query_product")
OFFER_TOOL = "offer_human_options"
VERDICT_TOOL = "record_refund_verdict"
REFUND_ROUTE = "refund_flow"
_UNKNOWN_TOOL = json.dumps({"ok": False, "error": "Unknown tool"})
_OK = json.dumps({"ok": True})
# Kept on the AIMessage only for agent_tools; langchain-openai never sends this key upstream.
_INVALID_KEY = "invalid_tool_call_ids"
_LOG_ROLE = {"human": "user", "ai": "assistant", "tool": "tool", "system": "system"}

logger = logging.getLogger("app.graph")
# Context-shape lines (`model_ctx`); since ch09 they carry no prompt text either.
context_logger = logging.getLogger("app.context")


class OfferHumanOptionsArgs(BaseModel):
    options: list[Literal["human", "ticket"]] = Field(
        min_length=1, description='Options to show the customer: "human" and/or "ticket".'
    )
    ticket_type: Literal["after_sales", "complaint", "inquiry"] | None = Field(
        default=None, description='Required when options include "ticket".'
    )
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)] = Field(
        description="One-sentence summary of the customer's problem, used as the ticket description."
    )

    @field_validator("options")
    @classmethod
    def _dedupe_and_order(cls, value: list[str]) -> list[str]:
        return [o for o in HUMAN_OPTIONS_ORDER if o in value]

    @model_validator(mode="after")
    def _ticket_needs_type(self):
        if "ticket" in self.options and self.ticket_type is None:
            raise ValueError("ticket_type is required when options include ticket")
        return self


@tool(OFFER_TOOL, args_schema=OfferHumanOptionsArgs)
def offer_human_options(options: list[str], summary: str, ticket_type: str | None = None) -> dict:
    """Offer the customer buttons to talk to a human agent and/or create a support ticket.

    Call this when the customer explicitly asks for a human or a ticket, or when the tools cannot
    find what is needed and a person has to follow up. It does not transfer the customer or create
    a ticket: the customer chooses with the buttons.
    """
    # Bound for its schema only; agent_tools handles the call locally.
    raise NotImplementedError


class RefundVerdictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")  # the order is never taken from the model

    decision: Literal["eligible", "not_eligible", "not_applicable"] = Field(
        description="eligible / not_eligible: whether the order can be refunded, exchanged or repaired. "
        "not_applicable: the customer is not asking about eligibility."
    )
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)] = Field(
        description="One sentence the customer can read explaining the decision."
    )


@tool(VERDICT_TOOL, args_schema=RefundVerdictArgs)
def record_refund_verdict(decision: str, reason: str) -> dict:
    """Record your refund decision for the order under review. Call it exactly once in refund mode.

    It only records the decision for the system; it changes no order. Then explain the decision to the customer.
    """
    # Bound for its schema only; agent_tools handles the call locally.
    raise NotImplementedError


def _aggregate_calls(raw_calls: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    """ch02 approach: strict JSON on the raw streamed args; anything else is flagged invalid."""
    calls: list[dict[str, Any]] = []
    for i, (_, raw) in enumerate(sorted(raw_calls.items())):
        try:
            args = json.loads(raw["args"], strict=False) if raw["args"].strip() else {}
        except json.JSONDecodeError:
            args = None
        invalid = not isinstance(args, dict)
        calls.append(
            {
                "id": raw["id"] or f"call_{i}",
                "name": raw["name"] or "",
                "args": {} if invalid else args,
                "invalid": invalid,
            }
        )
    return calls


def truncate_tool_result(result: ToolResult, max_tokens: int) -> ToolResult:
    """Spec 14: a result over max_tokens becomes {"ok", "truncated": true, "partial"} within max_tokens."""
    used = count_text_tokens(result.content)
    if used <= max_tokens:
        return result

    def wrap(partial: str) -> str:
        return json.dumps({"ok": result.ok, "truncated": True, "partial": partial}, ensure_ascii=False)

    room = max(0, max_tokens - count_text_tokens(wrap("")))
    keep = len(result.content) * room // used  # proportional cut of the original text
    content = wrap(result.content[:keep])
    while keep > 0 and count_text_tokens(content) > max_tokens:  # JSON escaping can push it over
        keep = keep * 9 // 10
        content = wrap(result.content[:keep])
    logger.info("tool result truncated name=%s tokens %d→%d limit=%d", result.name, used, count_text_tokens(content), max_tokens)
    return ToolResult(result.call_id, result.name, result.ok, content)


def assemble_model_input(
    system: SystemMessage, state: TurnState, *, layer1_budget: int
) -> tuple[list[BaseMessage], dict[str, Any]]:
    """Spec 6.4 order; returns the messages and the parts `model_ctx` reports (summary, layer sizes, materials)."""
    context = state.get("context") or {}
    summary = context.get("summary")
    layer2: list[BaseMessage] = list(context.get("layer2") or [])
    # Normally prepare_context already demoted layer 1 within budget; this only guards a misconfiguration.
    layer1: list[BaseMessage] = trim_messages(
        neutralize_history(context.get("layer1") or []),
        strategy="last",
        start_on="human",
        max_tokens=layer1_budget,
        token_counter=count_tokens,
    )
    resolved = state["resolved_message"]
    refund = None
    if state["route"] == REFUND_ROUTE:
        refund = refund_text(state["order"], picked="pick_order" in state["trace"])
    materials = materials_message(
        summary=summary,
        resolved=resolved if resolved and resolved != state["user_message"] else None,
        refund=refund,
        evidence=evidence_text(state["standard_question"], state["citations"]) if state["citations"] else None,
    )
    current, *steps = state["turn_messages"]
    refused = state.get("self_check_refused")
    refusal = (
        refusal_instruction(FaqOutcome([], [("evidence", SELF_CHECK, refused["reason"])], [], [refused["question"]]))
        if refused
        else None
    )
    messages = [
        system,
        *layer2,
        *layer1,
        current,
        *([materials] if materials else []),
        *([refusal] if refusal else []),
        *steps,
    ]
    return messages, {"summary": summary, "layer2": len(layer2), "layer1": len(layer1), "materials": materials}


def _model_ctx_line(message: BaseMessage) -> str:
    """One message as role + token count (+ tool names); the text itself is never logged."""
    line = f"  [{_LOG_ROLE.get(message.type, message.type)}] ({count_tokens([message])} tokens)"
    if isinstance(message, AIMessage) and message.tool_calls:
        line += f" <tool_calls: {','.join(c['name'] for c in message.tool_calls)}>"
    elif isinstance(message, ToolMessage) and message.name:
        line += f" <{message.name}>"
    return line


def _log_model_ctx(conversation_id: int, step: int, messages: list[BaseMessage], parts: dict[str, Any]) -> None:
    """`model_ctx` before every agent model call: the context's shape (layer sizes, per-message role and tokens).

    ch09: no prompt text, summary or user wording is logged (ch07 spec 9 logged them in full); the full prompt of
    each call is in the Langfuse trace instead.
    """
    a, b = parts["layer2"], parts["layer1"]
    summary = parts["summary"]
    header = (
        f"model_ctx conversation={conversation_id} step={step} summary_chars={len(summary) if summary else 0} "
        f"materials={'yes' if parts['materials'] else 'no'} "
        f"layer2_msgs={a} layer1_msgs={b} window_msgs={a + b} tokens≈{count_tokens(messages)}"
    )
    context_logger.info("\n".join([header, *(_model_ctx_line(m) for m in messages)]))


def output_cap_kwargs(model: BaseChatModel, max_output_tokens: int) -> dict[str, Any]:
    """Spec 5.3 output cap, in two forms bound together with the tools.

    `max_tokens`: langchain-openai sends it as `max_completion_tokens`, which OpenAI honours but DeepSeek ignores
    (live check: 703 output tokens, finish_reason=stop with a cap of 20). `extra_body.max_tokens` reaches the
    request body verbatim and DeepSeek honours it (20 tokens, finish_reason=length). A bound `extra_body` replaces
    the model's own one, so the model's `extra_body` (e.g. thinking disabled) is merged in, not dropped.
    """
    extra_body = {**(getattr(model, "extra_body", None) or {}), "max_tokens": max_output_tokens}
    return {"max_tokens": max_output_tokens, "extra_body": extra_body}


def bound_tools(registry: ToolRegistry, *, refund: bool) -> list[BaseTool]:
    """The tools the agent binds; the refund route adds record_refund_verdict. The startup budget self-check
    measures the refund set (the largest), so it reads this same list and cannot drift from what is bound."""
    tools: list[BaseTool] = [*(registry.get(name) for name in AGENT_TOOL_NAMES), offer_human_options]
    return [*tools, record_refund_verdict] if refund else tools


def build_agent_graph(
    model: BaseChatModel,
    registry: ToolRegistry,
    session_factory: async_sessionmaker[AsyncSession],
    *,
    shop_name: str,
    agent_name: str,
    max_results: int,
    max_steps: int,
    token_budget: int,
    max_output_tokens: int,
    tool_result_max_tokens: int,
    layer1_budget: int,
    self_checker: SelfChecker | None = None,
) -> CompiledStateGraph:
    system = build_agent_prompt(shop_name, agent_name)
    tools = bound_tools(registry, refund=False)
    # max_tokens goes through bind_tools' kwargs: a `.bind(max_tokens=...)` made *before* bind_tools is dropped
    # (RunnableBinding delegates bind_tools to the bare model), so the cap must be bound together with the tools.
    cap = output_cap_kwargs(model, max_output_tokens)
    model_with_tools = model.bind_tools(tools, **cap)
    model_final = model.bind_tools(tools, tool_choice="none", **cap)
    refund_tools = bound_tools(registry, refund=True)
    refund_with_tools = model.bind_tools(refund_tools, **cap)
    refund_final = model.bind_tools(refund_tools, tool_choice="none", **cap)

    async def self_check(state: TurnState) -> dict:
        """ch04 self-check at the subgraph entry: one verdict on the whole evidence bundle. Fails open (in the checker)."""
        if not state["citations"] or self_checker is None:
            return {}
        trace = visit(state, SELF_CHECK)
        call = FaqCall("evidence", state["standard_question"], {"items": state["citations"]})
        check = (await self_checker(state["user_message"], [call]))[call.call_id]
        if check.useful:
            return trace
        row = {
            "raw_question": state["user_message"],
            "source": SELF_CHECK,
            "reason": check.reason,
            "retrieved_chunks": state["retrieval_snapshot"],
        }
        return {
            **trace,
            "self_check_refused": {"question": state["standard_question"], "reason": check.reason},
            "low_confidence": [*state["low_confidence"], row],
        }

    async def agent_llm(state: TurnState) -> dict:
        trace = visit(state, "agent_llm")
        if state["agent_steps"] >= max_steps - 1:
            forced: str | None = "max_steps"
        elif state["agent_tokens"] >= token_budget:
            forced = "token_budget"
        else:
            forced = None

        messages, parts = assemble_model_input(system, state, layer1_budget=layer1_budget)
        refund_mode = state["route"] == REFUND_ROUTE
        _log_model_ctx(state["conversation_id"], state["agent_steps"] + 1, messages, parts)
        had_text = any(isinstance(m, AIMessage) and m.text for m in state["turn_messages"])

        aggregate: AIMessageChunk | None = None
        raw_calls: dict[int, dict[str, Any]] = {}
        streamed = ""
        if refund_mode:
            active = refund_final if forced else refund_with_tools
        else:
            active = model_final if forced else model_with_tools
        async for chunk in active.astream(messages):
            if chunk.text:
                # Until a tool call shows up (or always, when tool calls are ignored) this may be the answer.
                if (forced or not raw_calls) and has_tool_markup(streamed + chunk.text):
                    raise EmptyReplyError("Upstream returned tool-call markup instead of an answer")
                if not streamed and had_text:
                    emit({"type": "delta", "text": "\n\n"})  # stream-only step separator
                streamed += chunk.text
                emit({"type": "delta", "text": chunk.text})
            aggregate = chunk if aggregate is None else aggregate + chunk
            # LangChain parses truncated JSON leniently, so keep the raw args to validate strictly.
            for part in chunk.tool_call_chunks:
                entry = raw_calls.setdefault(part["index"] or 0, {"id": None, "name": None, "args": ""})
                entry["id"] = entry["id"] or part["id"]
                entry["name"] = entry["name"] or part["name"]
                entry["args"] += part["args"] or ""

        text = aggregate.text if aggregate is not None else ""
        calls = [] if forced else _aggregate_calls(raw_calls)  # a forced final answer ignores tool calls
        if not calls and not text:
            raise EmptyReplyError("Upstream returned a reply with no text")
        ai = AIMessage(
            content=text,
            tool_calls=[
                {"id": c["id"], "name": c["name"], "args": c["args"], "type": "tool_call"} for c in calls
            ],
            additional_kwargs={_INVALID_KEY: [c["id"] for c in calls if c["invalid"]]} if calls else {},
        )

        usage = aggregate.usage_metadata if aggregate is not None else None
        used = usage["total_tokens"] if usage else count_tokens(messages) + count_tokens([ai])

        stop_reason = state["stop_reason"]
        if forced:
            stop_reason = forced
        elif not calls:
            stop_reason = stop_reason or "answered"
        return {
            **trace,
            "turn_messages": [*state["turn_messages"], ai],
            "agent_steps": state["agent_steps"] + 1,
            "agent_tokens": state["agent_tokens"] + used,
            "stop_reason": stop_reason,
        }

    def after_llm(state: TurnState) -> str:
        last = state["turn_messages"][-1]
        # A forced final answer never keeps tool calls, so tool calls here always mean "run them".
        return "agent_tools" if isinstance(last, AIMessage) and last.tool_calls else END

    async def agent_tools(state: TurnState) -> dict:
        trace = visit(state, "agent_tools")
        last = state["turn_messages"][-1]
        invalid_ids = set(last.additional_kwargs.get(_INVALID_KEY, []))
        context = ToolContext(
            conversation_id=state["conversation_id"],
            session_factory=session_factory,
            max_results=max_results,
            user_id=state["user_id"],
            knowledge=None,
        )
        update: dict[str, Any] = {}
        tool_messages: list[ToolMessage] = []
        for call in last.tool_calls:
            call_id, name = call["id"] or "", call["name"]
            emit({"type": "tool", "call_id": call_id, "name": name, "status": "running", "ok": None})
            if call_id in invalid_ids:
                result = ToolResult(call_id, name, False, INVALID_ARGS)
            elif name == OFFER_TOOL:
                result, offer = _offer(call_id, call["args"])
                if offer is not None:
                    update.update(offer)
            elif name == VERDICT_TOOL:
                result, verdict = _verdict(call_id, call["args"], state)
                if verdict is not None:
                    update["refund_verdict"] = verdict
            elif name in AGENT_TOOL_NAMES:
                result = await registry.execute(call, context)
            else:
                result = ToolResult(call_id, name, False, _UNKNOWN_TOOL)
            result = truncate_tool_result(result, tool_result_max_tokens)
            emit({"type": "tool", "call_id": call_id, "name": name, "status": "done", "ok": result.ok})
            tool_messages.append(result.to_message())
        return {**trace, **update, "turn_messages": [*state["turn_messages"], *tool_messages]}

    graph = StateGraph(TurnState)
    graph.add_node(SELF_CHECK, self_check)
    graph.add_node("agent_llm", agent_llm)
    graph.add_node("agent_tools", agent_tools)
    graph.add_edge(START, SELF_CHECK)
    graph.add_edge(SELF_CHECK, "agent_llm")
    graph.add_conditional_edges("agent_llm", after_llm, ["agent_tools", END])
    graph.add_edge("agent_tools", "agent_llm")
    return graph.compile()


def _offer(call_id: str, args: dict) -> tuple[ToolResult, dict | None]:
    """Validate offer_human_options locally; on success return the state update (never touches the DB)."""
    try:
        parsed = OfferHumanOptionsArgs(**args)
    except ValidationError as exc:
        msg = "; ".join(str(err["msg"]) for err in exc.errors())
        error = json.dumps({"ok": False, "error": f"Invalid arguments: {msg}"})
        return ToolResult(call_id, OFFER_TOOL, False, error), None
    draft = (
        {"ticket_type": parsed.ticket_type, "description": parsed.summary} if "ticket" in parsed.options else None
    )
    return ToolResult(call_id, OFFER_TOOL, True, _OK), {"human_options": parsed.options, "ticket_draft": draft}


def _verdict(call_id: str, args: dict, state: TurnState) -> tuple[ToolResult, dict | None]:
    """Validate record_refund_verdict locally; the order id comes from State, never from the model."""
    try:
        parsed = RefundVerdictArgs(**args)
    except ValidationError as exc:
        msg = "; ".join(str(err["msg"]) for err in exc.errors())
        error = json.dumps({"ok": False, "error": f"Invalid arguments: {msg}"})
        return ToolResult(call_id, VERDICT_TOOL, False, error), None
    if state["route"] != REFUND_ROUTE or state["order"] is None:
        error = json.dumps({"ok": False, "error": "No order is under review."})
        return ToolResult(call_id, VERDICT_TOOL, False, error), None
    verdict = {"order_id": state["order_id"], "decision": parsed.decision, "reason": parsed.reason}
    return ToolResult(call_id, VERDICT_TOOL, True, _OK), verdict
