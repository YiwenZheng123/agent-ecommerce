"""The main agent: a hand-written ReAct subgraph agent_llm <-> agent_tools (spec 6)."""

import json
from typing import Annotated, Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator, model_validator
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.graph.state import TurnState, emit, visit
from app.memory.trimming import TokenCounter, trim_history
from app.prompts.agent import build_agent_prompt, evidence_message, refund_message, standardized_message
from app.prompts.scripts import HUMAN_OPTIONS_ORDER
from app.services.chat_service import INVALID_ARGS, EmptyReplyError, has_tool_markup
from app.services.faq_turn import neutralize_history
from app.tools.registry import ToolContext, ToolRegistry, ToolResult

AGENT_TOOL_NAMES = ("query_order", "query_logistics", "query_product")
OFFER_TOOL = "offer_human_options"
VERDICT_TOOL = "record_refund_verdict"
REFUND_ROUTE = "refund_flow"
_UNKNOWN_TOOL = json.dumps({"ok": False, "error": "Unknown tool"})
_OK = json.dumps({"ok": True})
# Kept on the AIMessage only for agent_tools; langchain-openai never sends this key upstream.
_INVALID_KEY = "invalid_tool_call_ids"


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


def build_agent_graph(
    model: BaseChatModel,
    registry: ToolRegistry,
    session_factory: async_sessionmaker[AsyncSession],
    *,
    shop_name: str,
    agent_name: str,
    history_token_budget: int,
    max_results: int,
    max_steps: int,
    token_budget: int,
    token_counter: TokenCounter = count_tokens_approximately,
) -> CompiledStateGraph:
    system = build_agent_prompt(shop_name, agent_name)
    tools: list[BaseTool] = [*(registry.get(name) for name in AGENT_TOOL_NAMES), offer_human_options]
    model_with_tools = model.bind_tools(tools)
    model_final = model.bind_tools(tools, tool_choice="none")
    refund_tools = [*tools, record_refund_verdict]
    refund_with_tools = model.bind_tools(refund_tools)
    refund_final = model.bind_tools(refund_tools, tool_choice="none")

    async def agent_llm(state: TurnState) -> dict:
        trace = visit(state, "agent_llm")
        if state["agent_steps"] >= max_steps - 1:
            forced: str | None = "max_steps"
        elif state["agent_tokens"] >= token_budget:
            forced = "token_budget"
        else:
            forced = None

        history = neutralize_history(trim_history(state["messages"], history_token_budget, token_counter))
        messages: list[BaseMessage] = [system, *history]
        refund_mode = state["route"] == REFUND_ROUTE
        if state["resolved_message"] and state["resolved_message"] != state["user_message"]:
            messages.append(standardized_message(state["resolved_message"]))
        if refund_mode:
            messages.append(refund_message(state["order"], picked="pick_order" in state["trace"]))
        if state["citations"]:
            messages.append(evidence_message(state["standard_question"], state["citations"]))
        messages.extend(state["turn_messages"])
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
        used = usage["total_tokens"] if usage else token_counter(messages) + token_counter([ai])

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
            emit({"type": "tool", "call_id": call_id, "name": name, "status": "done", "ok": result.ok})
            tool_messages.append(result.to_message())
        return {**trace, **update, "turn_messages": [*state["turn_messages"], *tool_messages]}

    graph = StateGraph(TurnState)
    graph.add_node("agent_llm", agent_llm)
    graph.add_node("agent_tools", agent_tools)
    graph.add_edge(START, "agent_llm")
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
