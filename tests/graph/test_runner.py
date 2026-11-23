"""GraphRunner: one graph run per chat turn over a SQLite checkpointer (spec 5.3, 5.4, 9, 10)."""

import asyncio
import json
from contextlib import contextmanager

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.output_parsers import PydanticOutputParser
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from sqlalchemy import func, select

from app.core.config import Settings
from app.db.models import Message
from app.graph.agent import build_agent_graph
from app.graph.builder import GraphDeps, build_graph
from app.graph.intent import IntentDecision, build_classifier
from app.graph.resolve import build_resolver
from app.graph.runner import GraphRunner, Options, TurnDone, thread_config
from app.knowledge.citations import Citation
from app.knowledge.query import build_rewriter
from app.prompts.scripts import COMPLAINT_REPLY, chitchat_reply
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.services.chat_service import Citations, TextDelta, ToolStatus
from app.tools import build_registry
from tests.graph.helpers import context_deps, kinds
from tests.fakes import ScriptedChatModel, ToolScriptedChatModel, tool_call_chunks
from tests.knowledge.fakes import FakeEmbedder, FakeVectorStore, POSTAGE_ALIASES, make_fake_pipeline, seed_kb

SHOP, AGENT = "Acme Store", "Ava"


def text(*parts: str) -> list[AIMessageChunk]:
    return [AIMessageChunk(content=p) for p in parts]


async def passthrough_resolver(message: str, window: list[dict]) -> tuple[str, str | None]:
    return message, None


class RecordingResolver:
    """Passes the message through and records (message, history text)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, message: str, history: str) -> tuple[str, str | None]:
        self.calls.append((message, history))
        return message, None


class RecordingClassifier:
    """Returns scripted intents in order (the last one repeats) and records (message, second argument)."""

    def __init__(self, *intents: str) -> None:
        self.intents = list(intents)
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, message: str, history: str) -> IntentDecision:
        self.calls.append((message, history))
        return IntentDecision(self.intents[min(len(self.calls), len(self.intents)) - 1], 0.9, None, "large")


async def no_expansion(standard_question: str, entity_hints: list[str]) -> list[str]:
    return []


@pytest.fixture
async def saver(tmp_path):
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite")) as s:
        yield s


async def make_runner(
    session_factory, saver, *, classifier=None, model=None, pipeline=None, resolver=None, tracing=None, callbacks=None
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
    )
    messages = MessageRepository(session_factory)
    deps = GraphDeps(
        resolver=resolver or passthrough_resolver,
        history_turns=3,
        classifier=classifier or RecordingClassifier("order"),
        pipeline=pipeline or make_fake_pipeline(session_factory),
        agent=agent,
        messages=messages,
        shop_name=SHOP,
        agent_name=AGENT,
        expander=no_expansion,
        registry=registry,
        session_factory=session_factory,
        max_results=5,
        **context_deps(session_factory),
    )
    graph = build_graph(deps, saver, callbacks)
    return GraphRunner(graph, registry, session_factory, messages, max_results=5, tracing=tracing), model


async def new_conversation(session_factory) -> int:
    return await ConversationRepository(session_factory).create("u1")


async def run(runner: GraphRunner, conversation_id: int, message: str) -> list:
    return [e async for e in runner.stream_turn(conversation_id, message, user_id="u1")]


async def state_of(runner: GraphRunner, conversation_id: int) -> dict:
    snapshot = await runner._graph.aget_state({"configurable": {"thread_id": str(conversation_id)}})
    return snapshot.values


async def message_rows(session_factory) -> list[tuple[str, str]]:
    async with session_factory() as session:
        rows = (await session.execute(select(Message).order_by(Message.id))).scalars().all()
    return [(r.role, r.content) for r in rows]


def joined(events: list) -> str:
    return "".join(e.text for e in events if isinstance(e, TextDelta))


async def test_three_turns_do_not_duplicate_history(seeded_session_factory, saver):
    runner, _ = await make_runner(seeded_session_factory, saver, classifier=RecordingClassifier("chitchat"))
    cid = await new_conversation(seeded_session_factory)
    per_turn = 0
    for message in ("hi", "hello again", "thanks"):
        await run(runner, cid, message)
        per_turn += len((await state_of(runner, cid))["turn_messages"])
    messages = (await state_of(runner, cid))["messages"]
    assert len(messages) == per_turn == 6
    async with seeded_session_factory() as session:
        rows = (await session.execute(select(Message).order_by(Message.id))).scalars().all()
    assert [m.id for m in messages] == [str(r.id) for r in rows]
    assert [m.content for m in messages] == [r.content for r in rows]


async def test_second_turn_sees_first_turn_messages(seeded_session_factory, saver):
    model = ToolScriptedChatModel(responses=[text("First answer"), text("Second answer")])
    runner, _ = await make_runner(seeded_session_factory, saver, model=model)
    cid = await new_conversation(seeded_session_factory)
    assert joined(await run(runner, cid, "My order is 1001")) == "First answer"
    assert joined(await run(runner, cid, "Where is it?")) == "Second answer"
    second_input = " ".join(str(m.content) for m in model.seen_inputs[1])
    assert "My order is 1001" in second_input
    assert "First answer" in second_input


async def test_resolver_sees_earlier_turn_through_history_window(seeded_session_factory, saver):
    resolver = RecordingResolver()
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "query_order", '{"order_id": "1001"}'),
            text("First answer"),
            text("Second answer"),
        ]
    )
    runner, _ = await make_runner(seeded_session_factory, saver, resolver=resolver, model=model)
    cid = await new_conversation(seeded_session_factory)
    await run(runner, cid, "Where is order 1001?")
    await run(runner, cid, "And now?")
    assert resolver.calls == [
        ("Where is order 1001?", "(no earlier messages)"),
        ("And now?", "Customer: Where is order 1001?\nAssistant: First answer"),
    ]


async def test_per_turn_fields_reset(seeded_session_factory, saver):
    runner, _ = await make_runner(
        seeded_session_factory, saver, classifier=RecordingClassifier("complaint", "chitchat")
    )
    cid = await new_conversation(seeded_session_factory)
    first = await run(runner, cid, "This is terrible")
    assert joined(first) == COMPLAINT_REPLY
    assert first[-2] == Options(["human", "ticket"])
    second = await run(runner, cid, "hello")
    assert not any(isinstance(e, Options) for e in second)
    state = await state_of(runner, cid)
    assert state["human_options"] == []
    assert state["ticket_draft"] is None
    assert "escalate" not in state["trace"]
    assert state["trace"][-1] == "log_turn"


async def test_failed_turn_does_not_pollute_history(seeded_session_factory, saver):
    model = ToolScriptedChatModel(responses=[text("Partial reply"), text("Second answer")], fail_on_call=0)
    runner, _ = await make_runner(seeded_session_factory, saver, model=model)
    cid = await new_conversation(seeded_session_factory)
    seen = []
    with pytest.raises(RuntimeError, match="upstream boom"):
        async for event in runner.stream_turn(cid, "First question", user_id="u1"):
            seen.append(event)
    assert seen == [TextDelta("Partial reply")]
    assert joined(await run(runner, cid, "Second question")) == "Second answer"
    state = await state_of(runner, cid)
    assert kinds(state["messages"]) == [(HumanMessage, "Second question"), (AIMessage, "Second answer")]
    assert state["trace"].count("log_turn") == 1 and state["trace"][0] == "prepare_context"
    assert "First question" not in " ".join(str(m.content) for m in model.seen_inputs[1])
    assert await message_rows(seeded_session_factory) == [
        ("user", "Second question"),
        ("assistant", "Second answer"),
    ]


async def test_cancelled_turn_leaves_history_untouched(seeded_session_factory, saver):
    model = ToolScriptedChatModel(responses=[text("Hel", "lo", " there"), text("Next answer")])
    runner, _ = await make_runner(seeded_session_factory, saver, model=model)
    cid = await new_conversation(seeded_session_factory)
    stream = runner.stream_turn(cid, "First question", user_id="u1")
    assert await anext(stream) == TextDelta("Hel")
    await stream.aclose()
    state = await state_of(runner, cid)
    assert state.get("messages", []) == []
    assert await message_rows(seeded_session_factory) == []
    # The lock was released: the next turn runs (and would hang otherwise).
    events = await asyncio.wait_for(run(runner, cid, "Second question"), timeout=5)
    assert joined(events) == "Next answer"
    assert kinds((await state_of(runner, cid))["messages"]) == [
        (HumanMessage, "Second question"),
        (AIMessage, "Next answer"),
    ]


async def test_same_conversation_turns_are_serialized(seeded_session_factory, saver):
    entered = asyncio.Event()
    release = asyncio.Event()
    calls: list[str] = []

    async def slow_classifier(message: str, history: str) -> IntentDecision:
        calls.append(message)
        entered.set()
        await release.wait()
        return IntentDecision("chitchat", 0.9, None, "large")

    runner, _ = await make_runner(seeded_session_factory, saver, classifier=slow_classifier)
    cid = await new_conversation(seeded_session_factory)
    first = asyncio.create_task(run(runner, cid, "hi"))
    await asyncio.wait_for(entered.wait(), timeout=5)
    second = asyncio.create_task(run(runner, cid, "hello again"))
    await asyncio.sleep(0.1)
    assert calls == ["hi"]  # the second turn has not reached the classifier
    release.set()
    await asyncio.wait_for(asyncio.gather(first, second), timeout=5)
    assert calls == ["hi", "hello again"]
    state = await state_of(runner, cid)
    assert len(state["messages"]) == 4
    assert [m.content for m in state["messages"] if isinstance(m, HumanMessage)] == ["hi", "hello again"]


async def test_checkpoint_survives_new_runner(seeded_session_factory, tmp_path):
    path = str(tmp_path / "persist.sqlite")
    cid = await new_conversation(seeded_session_factory)
    async with AsyncSqliteSaver.from_conn_string(path) as first_saver:
        runner, _ = await make_runner(
            seeded_session_factory, first_saver, model=ToolScriptedChatModel(responses=[text("First answer")])
        )
        await run(runner, cid, "My order is 1001")
    model = ToolScriptedChatModel(responses=[text("Second answer")])
    async with AsyncSqliteSaver.from_conn_string(path) as second_saver:
        runner, _ = await make_runner(seeded_session_factory, second_saver, model=model)
        assert joined(await run(runner, cid, "Where is it?")) == "Second answer"
        assert len((await state_of(runner, cid))["messages"]) == 4
    second_input = " ".join(str(m.content) for m in model.seen_inputs[0])
    assert "My order is 1001" in second_input and "First answer" in second_input


async def test_events_are_typed(seeded_session_factory, saver):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "query_order", '{"order_id": "1001"}'), text("Shipped.")]
    )
    runner, _ = await make_runner(seeded_session_factory, saver, model=model)
    cid = await new_conversation(seeded_session_factory)
    events = await run(runner, cid, "Where is order 1001?")
    assert events == [
        ToolStatus("c1", "query_order", "running", None),
        ToolStatus("c1", "query_order", "done", True),
        TextDelta("Shipped."),
        TurnDone(2, []),
    ]


async def test_citations_are_citation_objects(seeded_session_factory, saver):
    embedder = FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES)
    store = FakeVectorStore()
    await seed_kb(seeded_session_factory, embedder, store)
    pipeline = make_fake_pipeline(seeded_session_factory, embedder=embedder, store=store)
    runner, _ = await make_runner(
        seeded_session_factory,
        saver,
        classifier=RecordingClassifier("product_inquiry"),
        model=ToolScriptedChatModel(responses=[text("You can return it [1].")]),
        pipeline=pipeline,
    )
    cid = await new_conversation(seeded_session_factory)
    events = await run(runner, cid, "What is your return policy?")
    assert isinstance(events[-2], Citations)
    assert events[-2].items and all(isinstance(c, Citation) for c in events[-2].items)
    assert events[-2].items[0].n == 1


class JsonModeScriptedModel(ScriptedChatModel):
    """json_mode structured output over a streaming fake: the model streams JSON, a parser reads it."""

    def with_structured_output(self, schema, *, method=None, **kwargs):
        assert method == "json_mode"
        return self | PydanticOutputParser(pydantic_object=schema)


async def test_runner_never_streams_internal_llm_tokens(seeded_session_factory, saver):
    intent_model = JsonModeScriptedModel(chunks=['{"intent": "product', '_inquiry", "confidence": 0.9, "note": "INTENT_MARKER"}'])
    resolve_model = JsonModeScriptedModel(
        chunks=['{"standard_question": "What is your return policy?", ', '"note": "RESOLVE_MARKER"}']
    )
    rewrite_model = JsonModeScriptedModel(chunks=['{"standard_question": "x", "note": "REWRITE_MARKER"}'])
    embedder = FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES)
    store = FakeVectorStore()
    await seed_kb(seeded_session_factory, embedder, store)
    pipeline = make_fake_pipeline(
        seeded_session_factory,
        embedder=embedder,
        store=store,
        rewriter=build_rewriter(rewrite_model, "json_mode", timeout=5),
    )
    runner, _ = await make_runner(
        seeded_session_factory,
        saver,
        resolver=build_resolver(resolve_model, "json_mode", timeout=5),
        classifier=build_classifier(intent_model, "json_mode", timeout=5, min_confidence=0.6),
        model=ToolScriptedChatModel(responses=[text("You can return it [1].")]),
        pipeline=pipeline,
    )
    cid = await new_conversation(seeded_session_factory)
    events = await run(runner, cid, "can i send it back?")
    assert intent_model.seen_inputs and resolve_model.seen_inputs  # both real LLM chains ran
    assert rewrite_model.seen_inputs == []  # a resolved message is not rewritten a second time
    assert joined(events) == "You can return it [1]."
    for marker in ("INTENT_MARKER", "RESOLVE_MARKER", "REWRITE_MARKER", "refund", "standard_question"):
        assert not any(marker in e.text for e in events if isinstance(e, TextDelta))


async def test_chitchat_turn_streams_scripted_reply(seeded_session_factory, saver):
    runner, model = await make_runner(seeded_session_factory, saver, classifier=RecordingClassifier("chitchat"))
    cid = await new_conversation(seeded_session_factory)
    assert await run(runner, cid, "hi") == [TextDelta(chitchat_reply(SHOP, AGENT)), TurnDone(2, [])]
    assert model.seen_inputs == []
    async with seeded_session_factory() as session:
        assert (await session.execute(select(func.count()).select_from(Message))).scalar_one() == 2


@pytest.mark.parametrize(("user_id", "found"), [("customer-a", True), ("u1", False)])
async def test_user_id_drives_order_ownership(seeded_session_factory, saver, user_id, found):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "query_order", '{"order_id": "1011"}'), text("Ok.")]
    )
    runner, _ = await make_runner(seeded_session_factory, saver, model=model)
    cid = await new_conversation(seeded_session_factory)
    [e async for e in runner.stream_turn(cid, "Where is order 1011?", user_id=user_id)]
    # ch07: tool results are not persisted to MySQL; read the one the model saw on its follow-up call.
    assert not [role for role, _ in await message_rows(seeded_session_factory) if role == "tool"]
    tool_msg = next(m for m in model.seen_inputs[1] if isinstance(m, ToolMessage))
    assert json.loads(tool_msg.content)["found"] is found


async def test_stream_turn_yields_turn_done_with_message_id(seeded_session_factory, saver):
    runner, _ = await make_runner(seeded_session_factory, saver)
    cid = await new_conversation(seeded_session_factory)
    events = await run(runner, cid, "Where is my order?")
    done = [e for e in events if isinstance(e, TurnDone)]
    assert len(done) == 1 and events[-1] is done[0]
    async with seeded_session_factory() as session:
        rows = (await session.execute(select(Message).order_by(Message.id))).scalars().all()
    assert rows[-1].role == "assistant"
    assert done[0].message_id == rows[-1].id
    assert done[0].pool_ids == []


async def test_snapshot_for_message_finds_turn(seeded_session_factory, saver):
    runner, _ = await make_runner(seeded_session_factory, saver, classifier=RecordingClassifier("chitchat"))
    cid = await new_conversation(seeded_session_factory)
    first = [e for e in await run(runner, cid, "Hello there") if isinstance(e, TurnDone)][0]
    await run(runner, cid, "Hello again")
    # Stamp the first turn's final checkpoint with a recognisable snapshot via its own history entry.
    history = [s async for s in runner._graph.aget_state_history(thread_config(cid))]
    marked = next(s for s in history if s.values.get("turn_message_id") == first.message_id)
    await runner._graph.aupdate_state(marked.config, {"retrieval_snapshot": {"items": ["first-turn"]}})

    assert (await runner.feedback_lookup(cid, first.message_id))[0] == {"items": ["first-turn"]}
    assert (await runner.feedback_lookup(cid, 987654))[0] is None


async def test_feedback_lookup_swallows_errors(seeded_session_factory, saver):
    runner, _ = await make_runner(seeded_session_factory, saver)

    def boom(*args, **kwargs):
        raise RuntimeError("checkpoint store down")

    runner._graph.aget_state_history = boom
    assert await runner.feedback_lookup(1, 1) == (None, None)


class FakeTurnSpan:
    def __init__(self, tracing: "FakeTracing") -> None:
        self.tracing = tracing

    def finish(self, metadata: dict, intent: str | None) -> str | None:
        self.tracing.finished.append((metadata, intent))
        return f"trace-{len(self.tracing.finished)}"


class FakeTracing:
    """Records turns and finishes; hands out trace ids trace-1, trace-2, ..."""

    enabled = True

    def __init__(self) -> None:
        self.turns: list[tuple[int, str]] = []
        self.finished: list[tuple[dict, str | None]] = []

    def callbacks(self) -> list:
        return []

    @contextmanager
    def turn(self, conversation_id: int, user_id: str):
        self.turns.append((conversation_id, user_id))
        yield FakeTurnSpan(self)


async def test_runner_finishes_span_with_intent(seeded_session_factory, saver):
    tracing = FakeTracing()
    model = ToolScriptedChatModel(responses=[text("On its way."), text("Still on its way.")])
    runner, _ = await make_runner(seeded_session_factory, saver, tracing=tracing, model=model)
    cid = await new_conversation(seeded_session_factory)
    first = [e for e in await run(runner, cid, "Where is my order?") if isinstance(e, TurnDone)][0]
    await run(runner, cid, "And now?")

    assert tracing.turns == [(cid, "u1"), (cid, "u1")]
    metadata, intent = tracing.finished[0]
    assert intent == "order"
    assert set(metadata) == {"intent", "route", "gate", "evidence_confidence", "stop_reason", "agent_tokens"}
    assert metadata["intent"] == "order" and metadata["route"] == "business"
    assert (await state_of(runner, cid))["turn_trace_id"] == "trace-2"
    # 👎 on the first answer finds the first turn's trace, not the latest one.
    assert (await runner.feedback_lookup(cid, first.message_id))[1] == "trace-1"
    assert (await runner.feedback_lookup(cid, 987654))[1] is None


async def test_runner_without_tracing_saves_no_trace_id(seeded_session_factory, saver):
    runner, _ = await make_runner(seeded_session_factory, saver)
    cid = await new_conversation(seeded_session_factory)
    done = [e for e in await run(runner, cid, "Where is my order?") if isinstance(e, TurnDone)][0]
    assert (await state_of(runner, cid))["turn_trace_id"] is None
    assert (await runner.feedback_lookup(cid, done.message_id))[1] is None


class RecordingHandler(BaseCallbackHandler):
    def __init__(self) -> None:
        self.chains: list[str | None] = []

    def on_chain_start(self, serialized, inputs, **kwargs):
        self.chains.append(kwargs.get("name"))


async def test_graph_with_callbacks_invokes_handler(seeded_session_factory, saver):
    handler = RecordingHandler()
    runner, _ = await make_runner(seeded_session_factory, saver, callbacks=[handler])
    cid = await new_conversation(seeded_session_factory)
    # The run config (thread_id, stream_mode=custom, subgraphs) merges with the compile-time callbacks.
    events = await run(runner, cid, "Where is my order?")
    assert isinstance(events[-1], TurnDone)
    assert "prepare_context" in handler.chains and "log_turn" in handler.chains
