"""refund_flow subflow: order extraction, order-picker interrupt, expand + multi-query retrieval, refund options."""

import logging
from typing import Any

import pytest
from langchain_core.messages import AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from sqlalchemy import func, select

from app.core.config import Settings
from app.db.models import LowConfidenceQuestion, Message
from app.graph.agent import build_agent_graph
from app.graph.builder import GraphDeps, build_graph
from app.graph.intent import IntentDecision
from app.graph.orders import order_summary
from app.graph.state import turn_input
from app.prompts.scripts import FALLBACK_REPLY
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.tools import build_registry
from app.tools.mock_data import get_order
from tests.fakes import ToolScriptedChatModel, tool_call_chunks
from tests.graph.helpers import collect, context_deps, deltas
from tests.knowledge.fakes import FakeEmbedder, FakeVectorStore, POSTAGE_ALIASES, make_fake_pipeline, seed_kb

SHOP, AGENT = "Acme Store", "Ava"
WITH_ORDER = "Can order 1003 be returned?"
NO_ORDER = "Can I return what I bought?"
EXPANDED = ["How many days do I have to return an item?", "Who pays the return shipping?", "How is a refund paid?"]
SUBFLOW = "extract_order>fetch_order>expand_query>retrieve_multi>confidence_gate>agent_llm"


def text(*parts: str) -> list[AIMessageChunk]:
    return [AIMessageChunk(content=p) for p in parts]


class FakeExpander:
    def __init__(self, queries: list[str] | None = None) -> None:
        self.queries = EXPANDED if queries is None else queries
        self.calls: list[tuple[str, list[str]]] = []

    async def __call__(self, standard_question: str, entity_hints: list[str]) -> list[str]:
        self.calls.append((standard_question, list(entity_hints)))
        return list(self.queries)


def fixed_resolver(resolved: str | None = None):
    async def resolve(message: str, window: list[dict]) -> tuple[str, str | None]:
        return (resolved or message), None

    return resolve


async def refund_classifier(message: str, history: str) -> IntentDecision:
    return IntentDecision("refund_return", 0.9, None, "large")


async def after_sales_classifier(message: str, history: str) -> IntentDecision:
    return IntentDecision("after_sales", 0.9, None, "large")


async def make_pipeline(session_factory, *, min_rerank_score=0.0, fail=False):
    embedder = FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES)
    store = FakeVectorStore()
    await seed_kb(session_factory, embedder, store)
    store.fail = fail
    return make_fake_pipeline(session_factory, embedder=embedder, store=store, min_rerank_score=min_rerank_score)


async def make_graph(
    session_factory, *, model=None, expander=None, pipeline=None, resolver=None, summarizer=None, budget=None, classifier=None
):
    model = model or ToolScriptedChatModel(responses=[text("Here is what I found.")])
    registry = build_registry(Settings(llm_api_key="sk-test", _env_file=None))
    agent = build_agent_graph(
        model,
        registry,
        session_factory,
        shop_name=SHOP,
        agent_name=AGENT,
        max_output_tokens=2000,
        tool_result_max_tokens=1200,
        layer1_budget=100_000,
        max_results=5,
        max_steps=5,
        token_budget=100_000,
    )
    deps = GraphDeps(
        resolver=resolver or fixed_resolver(),
        history_turns=3,
        classifier=classifier or refund_classifier,
        pipeline=pipeline or await make_pipeline(session_factory),
        agent=agent,
        messages=MessageRepository(session_factory),
        shop_name=SHOP,
        agent_name=AGENT,
        expander=expander or FakeExpander(),
        registry=registry,
        session_factory=session_factory,
        max_results=5,
        **context_deps(session_factory, summarizer=summarizer, budget=budget),
    )
    return build_graph(deps, InMemorySaver()), model


async def start(graph, session_factory, message: str, user: str = "u1") -> tuple[list[dict], dict, dict]:
    conversation_id = await ConversationRepository(session_factory).create(user)
    config: dict[str, Any] = {"configurable": {"thread_id": str(conversation_id)}}
    events, state = await collect(graph, turn_input(conversation_id, user, message), config)
    return events, state, config


async def resume(graph, config: dict, order_id: str | None) -> tuple[list[dict], dict]:
    return await collect(graph, Command(resume={"order_id": order_id}), config)


async def pending_interrupt(graph, config: dict) -> tuple[tuple[str, ...], dict]:
    snapshot = await graph.aget_state(config)
    return snapshot.next, snapshot.tasks[0].interrupts[0].value


async def count(session_factory, table) -> int:
    async with session_factory() as session:
        return (await session.execute(select(func.count()).select_from(table))).scalar_one()


def path(state: dict) -> str:
    return ">".join(state["trace"])


async def test_order_id_in_message_skips_picker(seeded_session_factory):
    graph, _ = await make_graph(seeded_session_factory)
    _, state, config = await start(graph, seeded_session_factory, WITH_ORDER)
    assert SUBFLOW in path(state)
    assert "pick_order" not in state["trace"]
    assert state["trace"][-2:] == ["refund_options", "log_turn"]
    assert state["order_lookup"] == "found"
    assert state["order"]["order_id"] == "1003" and "phone" not in state["order"]
    assert state["queries"] == EXPANDED
    assert (await graph.aget_state(config)).next == ()


async def test_missing_order_interrupts_with_picker(seeded_session_factory):
    graph, model = await make_graph(seeded_session_factory, classifier=after_sales_classifier)
    before = await count(seeded_session_factory, Message)
    events, state, config = await start(graph, seeded_session_factory, NO_ORDER)
    nxt, value = await pending_interrupt(graph, config)
    assert nxt == ("pick_order",)
    assert value["kind"] == "order_picker" and value["reason"] == "missing"
    assert value["allow_policy_only"] is True
    assert value["orders"] and all("phone" not in o for o in value["orders"])
    assert len(value["orders"]) <= 10
    assert state["order_lookup"] == "missing" and state["order_id"] is None
    assert "log_turn" not in state["trace"]
    assert events == []
    assert len(model.seen_inputs) == 0
    assert await count(seeded_session_factory, Message) == before


async def test_resume_with_order_finishes_and_logs_once(seeded_session_factory):
    graph, _ = await make_graph(seeded_session_factory, classifier=after_sales_classifier)
    before = await count(seeded_session_factory, Message)
    _, _, config = await start(graph, seeded_session_factory, NO_ORDER)
    events, state = await resume(graph, config, "1003")
    assert "pick_order>fetch_order>expand_query>retrieve_multi>confidence_gate>agent_llm" in path(state)
    assert state["trace"].count("pick_order") == 1 and state["trace"].count("log_turn") == 1
    assert state["order_lookup"] == "found" and state["order"]["order_id"] == "1003"
    assert deltas(events) == "Here is what I found."
    async with seeded_session_factory() as session:
        rows = (await session.execute(select(Message).order_by(Message.id))).scalars().all()
    new = [(r.role, r.content) for r in rows][before:]
    assert new == [("user", NO_ORDER), ("assistant", "Here is what I found.")]
    assert (await graph.aget_state(config)).next == ()


async def test_resume_policy_only_has_no_refund_option(seeded_session_factory):
    # The agent tries to record a verdict without an order: it is rejected and no refund button appears.
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "record_refund_verdict", '{"decision": "eligible", "reason": "Fine."}'),
            text("Our policy allows returns within 7 days."),
        ]
    )
    expander = FakeExpander()
    graph, _ = await make_graph(seeded_session_factory, classifier=after_sales_classifier, model=model, expander=expander)
    _, _, config = await start(graph, seeded_session_factory, NO_ORDER)
    events, state = await resume(graph, config, None)
    assert "fetch_order" not in state["trace"]
    assert "pick_order>expand_query>retrieve_multi" in path(state)
    assert state["order_lookup"] == "policy_only"
    assert state["order"] is None and state["order_id"] is None
    assert state["refund_verdict"] is None and state["refund_draft"] is None
    assert "refund" not in state["human_options"]
    assert not any(e["type"] == "options" and "refund" in e["options"] for e in events)
    assert expander.calls == [(NO_ORDER, [])]


async def test_pick_order_rerun_emits_nothing(seeded_session_factory):
    graph, _ = await make_graph(seeded_session_factory, classifier=after_sales_classifier)
    first, _, config = await start(graph, seeded_session_factory, NO_ORDER)
    second, _ = await resume(graph, config, "1003")
    for event in [*first, *second]:
        assert event["type"] != "order_picker"
        assert "orders" not in event and "order" not in event
    assert {e["type"] for e in second} <= {"delta", "tool", "citations", "options"}


async def test_not_found_order_opens_picker_once(seeded_session_factory):
    graph, _ = await make_graph(seeded_session_factory)
    _, state, config = await start(graph, seeded_session_factory, "Can order 9999 be returned?")
    nxt, value = await pending_interrupt(graph, config)
    assert nxt == ("pick_order",)
    assert value["reason"] == "not_found"
    assert state["trace"][-2:] == ["extract_order", "fetch_order"]
    assert state["order_lookup"] == "not_found" and state["order_id"] is None
    _, state = await resume(graph, config, "1003")
    assert state["trace"].count("pick_order") == 1 and state["order_lookup"] == "found"


async def test_picked_order_not_found_is_policy_only(seeded_session_factory, monkeypatch):
    # Ruling R2: an order picked from the card that still comes back not found never reopens the picker.
    graph, _ = await make_graph(seeded_session_factory, classifier=after_sales_classifier)
    _, _, config = await start(graph, seeded_session_factory, NO_ORDER)
    monkeypatch.setattr("app.tools.definitions.order.get_order", lambda order_id: None)
    _, state = await resume(graph, config, "1003")
    assert state["trace"].count("pick_order") == 1
    assert "pick_order>fetch_order>expand_query" in path(state)
    assert state["order_lookup"] == "policy_only"
    assert state["order"] is None and state["order_id"] is None
    assert "refund" not in state["human_options"]
    assert (await graph.aget_state(config)).next == ()


async def test_extract_order_takes_first_and_ownership_still_checked(seeded_session_factory):
    # Extraction reads the resolved question (here a rewording of the message); 1012 belongs to customer-b.
    resolver = fixed_resolver("Can orders 1012 and 1003 be returned?")
    graph, _ = await make_graph(seeded_session_factory, resolver=resolver)
    _, state, config = await start(graph, seeded_session_factory, "can orders 1012 and 1003 be returned?", user="customer-a")
    assert "fetch_order" in state["trace"]
    nxt, value = await pending_interrupt(graph, config)
    assert nxt == ("pick_order",) and value["reason"] == "not_found"
    assert "1012" not in [o["order_id"] for o in value["orders"]]


async def test_refund_subflow_model_calls_only_expand_and_agent(seeded_session_factory):
    expander = FakeExpander()
    graph, model = await make_graph(seeded_session_factory, expander=expander)
    await start(graph, seeded_session_factory, WITH_ORDER)
    names = [i["name"] for i in order_summary(get_order("1003"))["items"]]
    assert expander.calls == [(WITH_ORDER, names)]
    assert len(model.seen_inputs) == 1  # fetch_order and retrieve_multi call no model


VERDICT_CASES = {
    "eligible": (
        [tool_call_chunks("c1", "record_refund_verdict", '{"decision": "eligible", "reason": "Within 7 days."}')],
        ["refund"],
    ),
    "not_eligible": (
        [tool_call_chunks("c1", "record_refund_verdict", '{"decision": "not_eligible", "reason": "Too late."}')],
        ["human", "ticket"],
    ),
    "not_applicable": (
        [
            tool_call_chunks("c1", "record_refund_verdict", '{"decision": "not_applicable", "reason": "Progress."}')
            + tool_call_chunks(
                "c2", "offer_human_options", '{"options": ["human"], "summary": "Asks for refund progress."}', 1
            )
        ],
        ["human"],
    ),
    "missing": ([], ["human", "ticket"]),
}


@pytest.mark.parametrize("case", list(VERDICT_CASES))
async def test_refund_options_by_verdict(seeded_session_factory, caplog, case):
    steps, expected = VERDICT_CASES[case]
    model = ToolScriptedChatModel(responses=[*steps, text("Here is my answer.")])
    graph, _ = await make_graph(seeded_session_factory, model=model)
    with caplog.at_level(logging.INFO, logger="app.graph"):
        events, state, _ = await start(graph, seeded_session_factory, WITH_ORDER)
    assert state["human_options"] == expected
    assert [e for e in events if e["type"] == "options"] == [{"type": "options", "options": expected}]
    if case == "eligible":
        assert state["refund_draft"] == {"order_id": "1003"}
        assert state["ticket_draft"] is None
    else:
        assert state["refund_draft"] is None
    if case in ("not_eligible", "missing"):
        assert state["ticket_draft"]["ticket_type"] == "after_sales"
        assert "1003" in state["ticket_draft"]["description"]
    if case == "not_eligible":
        assert "Too late." in state["ticket_draft"]["description"]
    if case == "not_applicable":
        assert state["ticket_draft"] is None
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("turn "))
    for field in (f"verdict={case}", "order_lookup=found", "queries=3", "route=refund_flow"):
        assert field in line
    assert "Within 7 days." not in caplog.text and "Too late." not in caplog.text


async def test_weak_evidence_in_refund_flow_falls_back(seeded_session_factory):
    pipeline = await make_pipeline(seeded_session_factory, min_rerank_score=2.0)
    graph, model = await make_graph(seeded_session_factory, pipeline=pipeline)
    events, state, _ = await start(graph, seeded_session_factory, WITH_ORDER)
    assert "retrieve_multi>confidence_gate>fallback_reply>log_turn" in path(state)
    assert "agent_llm" not in state["trace"] and "refund_options" not in state["trace"]
    assert len(model.seen_inputs) == 0
    assert deltas(events) == FALLBACK_REPLY
    async with seeded_session_factory() as session:
        rows = (await session.execute(select(LowConfidenceQuestion))).scalars().all()
    assert len(rows) == 1 and rows[0].raw_question == WITH_ORDER


async def test_refund_weak_gate_snapshot_lists_queries(seeded_session_factory):
    pipeline = await make_pipeline(seeded_session_factory, min_rerank_score=2.0)
    graph, _ = await make_graph(seeded_session_factory, pipeline=pipeline)
    await start(graph, seeded_session_factory, WITH_ORDER)
    async with seeded_session_factory() as session:
        rows = (await session.execute(select(LowConfidenceQuestion))).scalars().all()
    snapshot = rows[0].retrieved_chunks
    assert set(EXPANDED) <= set(snapshot["queries"]) and len(snapshot["queries"]) > len(EXPANDED)
    assert snapshot["items"] and "evidence_confidence" in rows[0].reason


async def test_resume_with_unoffered_order_raises(seeded_session_factory):
    graph, _ = await make_graph(seeded_session_factory, classifier=after_sales_classifier)
    _, _, config = await start(graph, seeded_session_factory, NO_ORDER, user="customer-a")
    with pytest.raises(ValueError, match="not offered"):
        await resume(graph, config, "1012")
    assert (await graph.aget_state(config)).next == ("pick_order",)  # still pending; nothing was written


async def test_policy_only_logs_dash_verdict(seeded_session_factory, caplog):
    graph, _ = await make_graph(seeded_session_factory, classifier=after_sales_classifier)
    _, _, config = await start(graph, seeded_session_factory, NO_ORDER)
    with caplog.at_level(logging.INFO, logger="app.graph"):
        await resume(graph, config, None)
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("turn "))
    assert "verdict=-" in line and "order_lookup=policy_only" in line


def fixed_output_resolver(resolved: str):
    async def resolve(message: str, _window: list[dict]) -> tuple[str, str | None]:
        return resolved, None

    return resolve


async def test_invented_order_id_is_rejected_and_opens_picker(seeded_session_factory, caplog):
    # The resolver wrote 1003 but neither the message nor the history contains it: treat as missing.
    graph, _ = await make_graph(seeded_session_factory, classifier=after_sales_classifier, resolver=fixed_output_resolver(WITH_ORDER))
    with caplog.at_level(logging.INFO, logger="app.graph"):
        _, state, config = await start(graph, seeded_session_factory, "这个能退吗")
    nxt, value = await pending_interrupt(graph, config)
    assert nxt == ("pick_order",) and value["reason"] == "missing"
    assert "fetch_order" not in state["trace"] and state["order_id"] is None
    assert "order_id_rejected=1" in caplog.text and "1003" not in caplog.text


async def test_order_id_from_history_is_accepted(seeded_session_factory):
    from app.graph.refund import extract_order

    state = {
        **turn_input(1, "u1", "can that one be returned?"),
        "resolved_message": WITH_ORDER,
        "history_window": [{"role": "user", "text": "Where is order 1003?"}],
        "trace": [],
    }
    assert (await extract_order(state))["order_id"] == "1003"


async def test_order_id_from_user_message_is_accepted(seeded_session_factory):
    from app.graph.refund import extract_order

    state = {**turn_input(1, "u1", "订单1003能退吗"), "resolved_message": WITH_ORDER, "history_window": [], "trace": []}
    assert (await extract_order(state))["order_id"] == "1003"


# Option A (user decision 2026-11-20, 「A 无订单号直接查政策」): a general refund / return / exchange policy question
# that names no order skips the picker and goes straight to policy retrieval, as if "policy only" were clicked.
POLICY_PATH = "extract_order>expand_query>retrieve_multi>confidence_gate>agent_llm"


async def test_policy_question_without_order_skips_picker(seeded_session_factory, caplog):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "record_refund_verdict", '{"decision": "eligible", "reason": "Fine."}'),
            text("Exchanges are possible within 30 days."),
        ]
    )
    expander = FakeExpander()
    graph, _ = await make_graph(seeded_session_factory, model=model, expander=expander)
    with caplog.at_level(logging.INFO, logger="app.graph"):
        events, state, config = await start(graph, seeded_session_factory, NO_ORDER)
    assert (await graph.aget_state(config)).next == ()
    assert POLICY_PATH in path(state)
    assert "pick_order" not in state["trace"] and "fetch_order" not in state["trace"]
    assert state["trace"][-2:] == ["refund_options", "log_turn"]
    assert state["order_lookup"] == "policy_only" and state["order"] is None and state["order_id"] is None
    assert state["refund_verdict"] is None and state["refund_draft"] is None
    assert "refund" not in state["human_options"]
    assert not any(e["type"] in ("order_picker", "options") and "refund" in e.get("options", []) for e in events)
    assert expander.calls == [(NO_ORDER, [])]
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("turn "))
    assert "verdict=-" in line and "order_lookup=policy_only" in line


async def test_policy_question_with_invented_order_id_skips_picker(seeded_session_factory):
    # The resolver wrote an order id nobody said: rejected, and a policy question still goes straight to policy.
    graph, _ = await make_graph(seeded_session_factory, resolver=fixed_output_resolver(WITH_ORDER))
    _, state, config = await start(graph, seeded_session_factory, "换货要多久？")
    assert (await graph.aget_state(config)).next == ()
    assert POLICY_PATH in path(state) and state["order_lookup"] == "policy_only"


async def test_after_sales_without_order_still_opens_picker(seeded_session_factory):
    graph, model = await make_graph(seeded_session_factory, classifier=after_sales_classifier)
    events, state, config = await start(graph, seeded_session_factory, "The hoodie I got is too small, swap it please")
    nxt, value = await pending_interrupt(graph, config)
    assert nxt == ("pick_order",) and value["reason"] == "missing"
    assert state["order_lookup"] == "missing" and events == [] and len(model.seen_inputs) == 0


async def test_policy_question_naming_unknown_order_still_opens_picker(seeded_session_factory):
    # The customer did name an order (not found / not theirs): the picker lets them choose the right one.
    graph, _ = await make_graph(seeded_session_factory)
    _, state, config = await start(graph, seeded_session_factory, "Can order 9999 be returned?")
    nxt, value = await pending_interrupt(graph, config)
    assert nxt == ("pick_order",) and value["reason"] == "not_found"
