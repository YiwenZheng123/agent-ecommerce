"""Deterministic refund subflow (spec 6): order extraction, order-picker interrupt, order lookup,
query expansion, multi-query retrieval, and the code-decided refund options after the agent."""

import json
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any

from langgraph.types import interrupt
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.graph.orders import picker_orders
from app.graph.state import TurnState, visit
from app.knowledge.citations import number_evidence
from app.knowledge.pipeline import RetrievalPipeline
from app.knowledge.snapshot import build_snapshot
from app.knowledge.query import Expander
from app.tools.registry import ToolContext, ToolRegistry

logger = logging.getLogger("app.graph")

Node = Callable[..., Awaitable[dict]]
# No \b: under Unicode a CJK character counts as \w, so "订单1003能退吗" would not match.
ORDER_ID_RE = re.compile(r"(?<!\d)\d{4,12}(?!\d)")
PICKER_KIND = "order_picker"
QUERY_ORDER = "query_order"
REFUND_TICKET_TYPE = "after_sales"
FALLBACK_OPTIONS = ["human", "ticket"]
POLICY_INTENT = "refund_return"


async def extract_order(state: TurnState) -> dict:
    """Take the first order id in the resolved question, but only if the customer or the history really said it.

    The resolver is an LLM: an id it wrote that appears in neither the message nor the history window it saw
    is invented, and the shared demo orders would make a guess fetchable. Reject it and fall back to the picker."""
    trace = visit(state, "extract_order")
    match = ORDER_ID_RE.search(state["resolved_message"])
    order_id = match.group() if match else None
    if order_id is not None:
        # The summary line is part of the history the resolver saw (ch07 spec 6.3: "the first order" may live
        # only in the summary).
        summary = (state.get("context") or {}).get("summary")
        seen = [state["user_message"], *(entry["text"] for entry in state["history_window"]), *([summary] if summary else [])]
        if not any(order_id in ORDER_ID_RE.findall(text) for text in seen):
            logger.info("order_id_rejected=1 conversation=%s", state["conversation_id"])
            order_id = None
    if order_id:
        return {**trace, "order_id": order_id, "order_lookup": None}
    # A general refund / return / exchange policy question that names no order goes straight to policy retrieval,
    # as if "policy only" were clicked (user decision 2026-11-20). A specific order's problem (after_sales) needs
    # the order: it gets the picker.
    lookup = "policy_only" if state["intent"] == POLICY_INTENT else "missing"
    return {**trace, "order_id": None, "order_lookup": lookup}


def make_pick_order() -> Node:
    async def pick_order(state: TurnState) -> dict:
        # On resume LangGraph re-runs this node from the top: nothing before interrupt() may have side
        # effects, and nothing here emits (the runner forwards the card from the snapshot).
        orders = picker_orders(state["user_id"])
        reason = "not_found" if state["order_lookup"] == "not_found" else "missing"
        answer = interrupt({"kind": PICKER_KIND, "orders": orders, "allow_policy_only": True, "reason": reason})
        if not isinstance(answer, dict) or "order_id" not in answer:
            raise ValueError("Resume value must be {'order_id': str | None}")
        order_id = answer["order_id"]
        if order_id is not None and order_id not in {o["order_id"] for o in orders}:
            raise ValueError("The selected order was not offered in the order picker")
        trace = visit(state, "pick_order")
        if order_id is None:
            return {**trace, "order_id": None, "order": None, "order_lookup": "policy_only"}
        return {**trace, "order_id": order_id}

    return pick_order


def make_fetch_order(
    registry: ToolRegistry, session_factory: async_sessionmaker[AsyncSession], max_results: int
) -> Node:
    async def fetch_order(state: TurnState) -> dict:
        trace = visit(state, "fetch_order")
        context = ToolContext(
            conversation_id=state["conversation_id"],
            session_factory=session_factory,
            max_results=max_results,
            user_id=state["user_id"],
            knowledge=None,
        )
        call = {"id": "fetch_order", "name": QUERY_ORDER, "args": {"order_id": state["order_id"]}, "type": "tool_call"}
        result = await registry.execute(call, context)
        payload = json.loads(result.content)
        if result.ok and payload.get("found"):
            # The customer-safe summary only: the masked phone number stays out of State and prompts.
            order = {k: v for k, v in payload["order"].items() if k != "phone"}
            return {**trace, "order": order, "order_lookup": "found"}
        if not result.ok:
            logger.info("order_lookup_error conversation=%s", state["conversation_id"])
        # Ruling R2: an order picked from the card that still is not found means policy-only, no second picker.
        picked = "pick_order" in state["trace"]
        return {**trace, "order_id": None, "order": None, "order_lookup": "policy_only" if picked else "not_found"}

    return fetch_order


def make_expand_query(expander: Expander) -> Node:
    async def expand_query(state: TurnState) -> dict:
        trace = visit(state, "expand_query")
        order = state["order"]
        hints = [item["name"] for item in order["items"]] if order else []
        # The expander returns [] on any failure (and logs it): retrieval then uses the standard question alone.
        queries = await expander(state["resolved_message"], hints)
        return {**trace, "queries": queries}

    return expand_query


def make_retrieve_multi(pipeline: RetrievalPipeline, snapshot_top_n: int) -> Node:
    async def retrieve_multi(state: TurnState) -> dict:
        trace = visit(state, "retrieve_multi")
        # Backend failures propagate (error event, never the low-confidence pool), as in ch05 retrieve.
        result = await pipeline.run_many(state["resolved_message"], state["queries"])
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

    return retrieve_multi


async def refund_options(state: TurnState) -> dict:
    """Code-decided options after the refund agent (spec 6.2); they override the agent's own offer."""
    trace = visit(state, "refund_options")
    if state["order"] is None:
        # Policy-only: keep whatever the agent offered (never a refund button).
        return trace
    order_id = state["order_id"]
    verdict = state["refund_verdict"]
    decision = verdict["decision"] if verdict else None
    update: dict[str, Any] = {**trace}
    if decision == "eligible":
        update.update(human_options=["refund"], refund_draft={"order_id": order_id}, ticket_draft=None)
    elif decision == "not_eligible":
        description = f"Refund request for order {order_id} was declined: {verdict['reason']}"
        update.update(
            human_options=list(FALLBACK_OPTIONS),
            refund_draft=None,
            ticket_draft={"ticket_type": REFUND_TICKET_TYPE, "description": description},
        )
    elif decision is None:
        description = f"Refund eligibility for order {order_id} needs a manual review."
        update.update(
            human_options=list(FALLBACK_OPTIONS),
            refund_draft=None,
            ticket_draft={"ticket_type": REFUND_TICKET_TYPE, "description": description},
        )
    # not_applicable: the agent's own offer_human_options result stands.
    return update


def after_extract(state: TurnState) -> str:
    if state["order_id"]:
        return "fetch_order"
    return "expand_query" if state["order_lookup"] == "policy_only" else "pick_order"


def after_fetch(state: TurnState) -> str:
    # not_found only comes before any picker in this turn (fetch_order turns a picked miss into policy_only).
    return "pick_order" if state["order_lookup"] == "not_found" else "expand_query"


def after_pick(state: TurnState) -> str:
    return "fetch_order" if state["order_id"] else "expand_query"


def verdict_label(state: TurnState) -> str:
    """Summary-log verdict: the decision, `missing` when an order was reviewed without one, else `-`."""
    if state["refund_verdict"]:
        return state["refund_verdict"]["decision"]
    if state["order"] is not None and "refund_options" in state["trace"]:
        return "missing"
    return "-"
