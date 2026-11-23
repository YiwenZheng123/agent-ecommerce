import logging
from typing import Any

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import func, select

from app.core.config import Settings
from app.db.models import LowConfidenceQuestion, Message, Ticket
from app.graph.agent import build_agent_graph
from app.prompts.agent import MATERIALS_HEADER
from app.graph.builder import GraphDeps, build_graph
from app.graph.intent import IntentDecision, build_classifier
from app.graph.state import INTENTS, ROUTE_OF, turn_input
from app.knowledge.self_check import FaqCheck
from app.knowledge.vector_store import KnowledgeUnavailableError
from app.prompts.scripts import COMPLAINT_REPLY, FALLBACK_REPLY, OTHER_REPLY, chitchat_reply
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.tools import build_registry
from tests.fakes import ScriptedChatModel, ToolScriptedChatModel
from tests.graph.helpers import collect, context_deps, deltas
from tests.knowledge.fakes import FakeEmbedder, FakeVectorStore, POSTAGE_ALIASES, make_fake_pipeline, seed_kb

SHOP, AGENT = "Acme Store", "Ava"
RETURNS_Q = "What is your return policy?"
REFUND_Q = "Can order 1003 be returned?"
REFUND_NODES = ["extract_order", "fetch_order", "expand_query", "retrieve_multi", "confidence_gate"]


async def passthrough_resolver(message: str, window: list[dict]) -> tuple[str, str | None]:
    return message, None


def fixed_classifier(intent: str):
    async def classify(message: str, history: str) -> IntentDecision:
        return IntentDecision(intent, 0.9, None, "large")

    return classify


async def no_expansion(standard_question: str, entity_hints: list[str]) -> list[str]:
    return []


def count_calls(model: ToolScriptedChatModel) -> int:
    """Number of times the chat model was called (one recorded input per call)."""
    return len(model.seen_inputs)


def text(*parts: str) -> list[AIMessageChunk]:
    return [AIMessageChunk(content=p) for p in parts]


async def make_pipeline(session_factory, *, min_rerank_score=0.0, fail=False):
    embedder = FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES)
    store = FakeVectorStore()
    await seed_kb(session_factory, embedder, store)
    store.fail = fail
    return make_fake_pipeline(session_factory, embedder=embedder, store=store, min_rerank_score=min_rerank_score)


async def make_graph(
    session_factory,
    *,
    intent="logistics",
    classifier=None,
    model=None,
    pipeline=None,
    self_checker=None,
    flywheel=None,
):
    model = model or ToolScriptedChatModel(responses=[text("Your order is on its way.")])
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
        self_checker=self_checker,
    )
    deps = GraphDeps(
        resolver=passthrough_resolver,
        history_turns=3,
        classifier=classifier or fixed_classifier(intent),
        pipeline=pipeline or await make_pipeline(session_factory),
        agent=agent,
        messages=MessageRepository(session_factory),
        shop_name=SHOP,
        agent_name=AGENT,
        expander=no_expansion,
        registry=registry,
        session_factory=session_factory,
        max_results=5,
        **context_deps(session_factory),
        flywheel=flywheel,
    )
    return build_graph(deps, InMemorySaver()), model


async def run_turn(graph, session_factory, message: str) -> tuple[list[dict], dict, int]:
    conversation_id = await ConversationRepository(session_factory).create("u1")
    config: dict[str, Any] = {"configurable": {"thread_id": str(conversation_id)}}
    events, state = await collect(graph, turn_input(conversation_id, "u1", message), config)
    return events, state, conversation_id


async def count(session_factory, table) -> int:
    async with session_factory() as session:
        return (await session.execute(select(func.count()).select_from(table))).scalar_one()


def options_events(events: list[dict]) -> list[dict]:
    return [e for e in events if e["type"] == "options"]


@pytest.mark.parametrize("intent", INTENTS)
async def test_routes_each_intent(seeded_session_factory, intent):
    graph, _ = await make_graph(seeded_session_factory, intent=intent)
    # The refund subflow needs an order id in the message, or it pauses at the order picker.
    message = REFUND_Q if ROUTE_OF[intent] == "refund_flow" else RETURNS_Q
    _, state, _ = await run_turn(graph, seeded_session_factory, message)
    trace = state["trace"]
    assert trace[:4] == ["prepare_context", "resolve_reference", "classify_intent", "route"]
    assert trace[-1] == "log_turn"
    assert state["intent"] == intent
    assert state["route"] == ROUTE_OF[intent]
    if state["route"] == "knowledge":
        assert "retrieve" in trace and "confidence_gate" in trace
        assert "agent_llm" in trace  # strong evidence (min score 0) -> agent subgraph
    elif state["route"] == "escalate":
        assert "escalate" in trace and "agent_llm" not in trace
    elif state["route"] == "fallback_script":
        assert "fallback_script" in trace and "agent_llm" not in trace
    elif state["route"] == "business":
        assert "agent_llm" in trace and "retrieve" not in trace and "confidence_gate" not in trace
    else:
        assert state["route"] == "refund_flow"
        assert [n for n in trace if n in REFUND_NODES] == REFUND_NODES
        assert "retrieve" not in trace and "pick_order" not in trace
        assert trace[-3:] == ["agent_llm", "refund_options", "log_turn"]


async def test_knowledge_strong_passes_evidence_to_agent(seeded_session_factory):
    graph, model = await make_graph(seeded_session_factory, intent="product_inquiry")
    events, state, _ = await run_turn(graph, seeded_session_factory, RETURNS_Q)
    assert state["gate"] == "strong"
    assert state["retrieval_status"] == "sufficient"
    assert count_calls(model) == 1
    cites = [e for e in events if e["type"] == "citations"]
    assert len(cites) == 1 and cites[0]["items"] == state["citations"] and state["citations"]
    assert cites[0]["items"][0]["n"] == 1
    # The evidence reaches the model in the materials message (a HumanMessage), not the system prompt.
    seen = model.seen_inputs[0]
    found = [m for m in seen if isinstance(m, HumanMessage) and m.content.startswith(MATERIALS_HEADER)]
    assert len(found) == 1
    evidence = found[0].content.split("Knowledge evidence\n", 1)[1]
    first = state["citations"][0]
    assert f"[{first['n']}] Q: {first['question']} A: {first['answer']}" in evidence
    assert first["answer"] not in seen[0].content


async def test_self_check_refusal_pooled_without_citations_event(seeded_session_factory):
    async def refuse(raw_question, calls):
        return {c.call_id: FaqCheck(c.call_id, False, "Evidence is off topic.") for c in calls}

    graph, model = await make_graph(seeded_session_factory, intent="product_inquiry", self_checker=refuse)
    events, state, _ = await run_turn(graph, seeded_session_factory, RETURNS_Q)
    assert state["trace"][-3:] == ["self_check", "agent_llm", "log_turn"]
    assert state["citations"] and not [e for e in events if e["type"] == "citations"]
    assert any(isinstance(m, SystemMessage) and "NOT sufficient" in m.content for m in model.seen_inputs[0])
    async with seeded_session_factory() as session:
        row = (await session.execute(select(LowConfidenceQuestion))).scalars().one()
    assert row.source == "self_check" and row.reason == "Evidence is off topic."
    assert row.raw_question == RETURNS_Q and row.retrieved_chunks["items"]


async def test_knowledge_weak_returns_fallback_and_pools(seeded_session_factory):
    pipeline = await make_pipeline(seeded_session_factory, min_rerank_score=2.0)
    graph, model = await make_graph(seeded_session_factory, intent="product_inquiry", pipeline=pipeline)
    events, state, _ = await run_turn(graph, seeded_session_factory, RETURNS_Q)
    assert deltas(events) == FALLBACK_REPLY
    assert count_calls(model) == 0
    assert state["gate"] == "weak" and state["citations"] == []
    assert not [e for e in events if e["type"] == "citations"]
    async with seeded_session_factory() as session:
        rows = (await session.execute(select(LowConfidenceQuestion))).scalars().all()
    assert len(rows) == 1
    assert rows[0].source == "retrieval_low_conf"
    assert rows[0].raw_question == RETURNS_Q
    assert "evidence_confidence" in rows[0].reason and "< 2.00" in rows[0].reason
    assert rows[0].retrieved_chunks["items"]
    assert options_events(events) == [{"type": "options", "options": ["human", "ticket"]}]
    assert state["ticket_draft"] == {"ticket_type": "inquiry", "description": RETURNS_Q}


async def test_weak_gate_pools_with_snapshot(seeded_session_factory):
    pipeline = await make_pipeline(seeded_session_factory, min_rerank_score=2.0)
    graph, _ = await make_graph(seeded_session_factory, intent="product_inquiry", pipeline=pipeline)
    _, state, _ = await run_turn(graph, seeded_session_factory, RETURNS_Q)
    assert state["retrieval_snapshot"]["items"] and state["evidence_confidence"] is not None
    async with seeded_session_factory() as session:
        row = (await session.execute(select(LowConfidenceQuestion))).scalars().one()
    assert row.source == "retrieval_low_conf" and "evidence_confidence" in row.reason
    assert row.retrieved_chunks["items"] and row.retrieved_chunks["confidence"] is not None


class RecordingFlywheel:
    def __init__(self) -> None:
        self.scheduled: list[list[int]] = []

    def schedule(self, pool_ids) -> None:
        self.scheduled.append(list(pool_ids))


async def test_log_turn_schedules_pool_ids(seeded_session_factory):
    flywheel = RecordingFlywheel()
    pipeline = await make_pipeline(seeded_session_factory, min_rerank_score=2.0)
    graph, _ = await make_graph(seeded_session_factory, intent="product_inquiry", pipeline=pipeline, flywheel=flywheel)
    _, state, _ = await run_turn(graph, seeded_session_factory, RETURNS_Q)
    async with seeded_session_factory() as session:
        pool_id = (await session.execute(select(LowConfidenceQuestion.id))).scalar_one()
    assert state["turn_pool_ids"] == [pool_id]
    assert flywheel.scheduled == [[pool_id]]


async def test_log_turn_without_pool_rows_schedules_nothing(seeded_session_factory):
    flywheel = RecordingFlywheel()
    graph, _ = await make_graph(seeded_session_factory, intent="other", flywheel=flywheel)
    await run_turn(graph, seeded_session_factory, "how old is your boss")
    assert flywheel.scheduled == []


async def test_retrieval_outage_raises_and_writes_nothing(seeded_session_factory):
    pipeline = await make_pipeline(seeded_session_factory, fail=True)
    graph, model = await make_graph(seeded_session_factory, intent="refund_return", pipeline=pipeline)
    with pytest.raises(KnowledgeUnavailableError):
        await run_turn(graph, seeded_session_factory, REFUND_Q)  # outage inside retrieve_multi
    assert count_calls(model) == 0
    assert await count(seeded_session_factory, Message) == 0
    assert await count(seeded_session_factory, LowConfidenceQuestion) == 0


async def test_escalate_offers_human_and_ticket(seeded_session_factory):
    graph, model = await make_graph(seeded_session_factory, intent="complaint")
    events, state, _ = await run_turn(graph, seeded_session_factory, "I want to complain " + "x" * 1200)
    assert count_calls(model) == 0
    assert deltas(events) == COMPLAINT_REPLY
    assert state["human_options"] == ["human", "ticket"]
    assert state["ticket_draft"]["ticket_type"] == "complaint"
    assert len(state["ticket_draft"]["description"]) == 1000
    assert options_events(events) == [{"type": "options", "options": ["human", "ticket"]}]
    assert await count(seeded_session_factory, Ticket) == 0


async def test_fallback_script_other_no_model_call(seeded_session_factory):
    graph, model = await make_graph(seeded_session_factory, intent="other")
    events, state, _ = await run_turn(graph, seeded_session_factory, "how old is your boss")
    assert count_calls(model) == 0
    assert deltas(events) == OTHER_REPLY
    assert options_events(events) == []
    assert state["human_options"] == [] and state["ticket_draft"] is None
    assert state["trace"][-2:] == ["fallback_script", "log_turn"]


async def test_chitchat_fixed_reply_without_model(seeded_session_factory):
    graph, model = await make_graph(seeded_session_factory, intent="chitchat")
    events, state, _ = await run_turn(graph, seeded_session_factory, "hello there")
    assert count_calls(model) == 0
    assert deltas(events) == chitchat_reply(SHOP, AGENT)
    assert options_events(events) == []
    assert state["human_options"] == [] and state["ticket_draft"] is None


async def test_log_turn_persists_turn_and_merges_messages(seeded_session_factory):
    graph, _ = await make_graph(seeded_session_factory, intent="order")
    _, state, conversation_id = await run_turn(graph, seeded_session_factory, "Where is order 1001?")
    async with seeded_session_factory() as session:
        rows = (
            await session.execute(
                select(Message).where(Message.conversation_id == conversation_id).order_by(Message.id)
            )
        ).scalars().all()
    assert [(r.role, r.content) for r in rows] == [
        ("user", "Where is order 1001?"),
        ("assistant", "Your order is on its way."),
    ]
    assert len(state["messages"]) == len(state["turn_messages"]) == 2
    assert isinstance(state["messages"][0], HumanMessage)
    assert state["messages"][-1].content == "Your order is on its way."
    assert [m.id for m in state["messages"]] == [str(r.id) for r in rows]


async def test_options_event_comes_after_text(seeded_session_factory):
    graph, _ = await make_graph(seeded_session_factory, intent="complaint")
    events, _, _ = await run_turn(graph, seeded_session_factory, "This is terrible service")
    kinds = [e["type"] for e in events]
    last_delta = max(i for i, k in enumerate(kinds) if k == "delta")
    assert kinds.index("options") > last_delta
    assert kinds[-1] == "options"


class JsonModeScriptedModel(ScriptedChatModel):
    """ScriptedChatModel with json_mode structured output: the real model streams JSON, a parser reads it."""

    def with_structured_output(self, schema, *, method=None, **kwargs):
        assert method == "json_mode"
        return self | PydanticOutputParser(pydantic_object=schema)


async def test_internal_llm_tokens_not_streamed(seeded_session_factory):
    intent_model = JsonModeScriptedModel(chunks=['{"int', 'ent": "chi', 'tchat", "confidence": 0.9}'])
    classifier = build_classifier(intent_model, "json_mode", timeout=5, min_confidence=0.6)
    graph, _ = await make_graph(seeded_session_factory, classifier=classifier)
    events, state, _ = await run_turn(graph, seeded_session_factory, "hi!")
    assert intent_model.seen_inputs  # the real chain ran
    assert state["intent"] == "chitchat"
    assert deltas(events) == chitchat_reply(SHOP, AGENT)
    assert not any("intent" in str(e) for e in events)


async def test_summary_log_line_has_no_user_text(seeded_session_factory, caplog):
    graph, _ = await make_graph(seeded_session_factory, intent="complaint")
    with caplog.at_level(logging.INFO, logger="app.graph"):
        await run_turn(graph, seeded_session_factory, "secret phone 13800001001")
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("turn ")]
    assert len(lines) == 1
    line = lines[0]
    for field in ("intent=complaint", "route=escalate", "trace=prepare_context>resolve_reference>", "gate=None",
                  "confidence=0.90", "intent_error=None", "resolve_error=None", "intent_model=large",
                  "options=human,ticket", "latency_ms=-1", "tools=", "stop_reason=None"):
        assert field in line
    assert "13800001001" not in caplog.text and "secret" not in caplog.text


async def test_latency_from_turn_started(seeded_session_factory, caplog):
    import time

    graph, _ = await make_graph(seeded_session_factory, intent="chitchat")
    conversation_id = await ConversationRepository(seeded_session_factory).create("u1")
    config = {"configurable": {"thread_id": str(conversation_id), "turn_started": time.monotonic() - 0.06}}
    with caplog.at_level(logging.INFO, logger="app.graph"):
        await collect(graph, turn_input(conversation_id, "u1", "hi"), config)
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("turn "))
    latency = int(line.rsplit("latency_ms=", 1)[1])
    assert latency >= 50


async def test_second_turn_extends_checkpointed_history(seeded_session_factory):
    graph, _ = await make_graph(seeded_session_factory, intent="chitchat")
    conversation_id = await ConversationRepository(seeded_session_factory).create("u1")
    config = {"configurable": {"thread_id": str(conversation_id)}}
    await collect(graph, turn_input(conversation_id, "u1", "hi"), config)
    _, state = await collect(graph, turn_input(conversation_id, "u1", "hello again"), config)
    assert [m.content for m in state["messages"] if isinstance(m, HumanMessage)] == ["hi", "hello again"]
    assert len(state["messages"]) == 4
    assert state["trace"][0] == "prepare_context"
    assert state["trace"].count("log_turn") == 1


async def test_failed_history_write_emits_no_options(seeded_session_factory, monkeypatch):
    graph, _ = await make_graph(seeded_session_factory, intent="complaint")
    conversation_id = await ConversationRepository(seeded_session_factory).create("u1")
    config: dict[str, Any] = {"configurable": {"thread_id": str(conversation_id)}}

    async def failing(*args, **kwargs):
        raise RuntimeError("db down")

    monkeypatch.setattr(MessageRepository, "append_turn", failing)
    events: list[dict] = []
    with pytest.raises(RuntimeError):
        async for part in graph.astream(
            turn_input(conversation_id, "u1", "I want to complain"),
            config,
            stream_mode="custom",
            subgraphs=True,
            version="v2",
        ):
            events.append(part["data"])
    assert options_events(events) == []
    assert not [e for e in events if e["type"] == "citations"]
