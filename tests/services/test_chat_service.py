import json
from typing import Annotated, Any

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel
from sqlalchemy import select

from app.db.models import LowConfidenceQuestion, Message
from app.knowledge.self_check import FaqCheck
from app.prompts.customer_service import build_chat_prompt
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.services.chat_service import (
    ChatService,
    Citations,
    EmptyReplyError,
    TextDelta,
    ToolStatus,
    has_tool_markup,
)
from app.tools.definitions.faq import query_faq
from app.tools.registry import ToolRegistry
from tests.fakes import ToolScriptedChatModel, tool_call_chunks
from tests.knowledge.fakes import (
    POSTAGE_ALIASES,
    FakeEmbedder,
    FakeReranker,
    FakeVectorStore,
    make_fake_pipeline,
    seed_kb,
)


class NoArgs(BaseModel):
    context: Annotated[Any, InjectedToolArg]


def make_registry() -> tuple[ToolRegistry, dict]:
    state = {"lookup_calls": 0}

    @tool(args_schema=NoArgs)
    async def lookup(context: Any = None) -> dict:
        """Look something up."""
        state["lookup_calls"] += 1
        return {"ok": True, "v": 1}

    @tool(args_schema=NoArgs)
    async def fails(context: Any = None) -> dict:
        """Always reports failure."""
        return {"ok": False, "error": "x"}

    registry = ToolRegistry(timeout_seconds=1, max_retries=0, backoff_seconds=0)
    registry.register(lookup)
    registry.register(fails)
    return registry, state


def text(s: str) -> list[AIMessageChunk]:
    return [AIMessageChunk(content=s)]


@pytest.fixture
async def conversation_id(session_factory) -> int:
    return await ConversationRepository(session_factory).create(user_id="u1")


def make_service(model, session_factory, max_calls=3, budget=10_000):
    registry, state = make_registry()
    service = ChatService(
        model=model,
        registry=registry,
        prompt=build_chat_prompt("Acme", "Aria"),
        messages=MessageRepository(session_factory),
        session_factory=session_factory,
        history_token_budget=budget,
        max_results=10,
        max_calls_per_turn=max_calls,
    )
    return service, state


async def collect(service, cid, message="Hi"):
    return [event async for event in service.stream_turn(cid, message, user_id="u1")]


async def stored(session_factory) -> list[Message]:
    async with session_factory() as session:
        return list((await session.execute(select(Message).order_by(Message.id))).scalars())


def statuses(events):
    return [e for e in events if isinstance(e, ToolStatus)]


async def test_no_tool_streams_and_persists(session_factory, conversation_id):
    model = ToolScriptedChatModel(responses=[[AIMessageChunk(content="Hel"), AIMessageChunk(content="lo")]])
    service, _ = make_service(model, session_factory)
    events = await collect(service, conversation_id)
    assert events == [TextDelta("Hel"), TextDelta("lo")]
    assert len(await stored(session_factory)) == 2
    assert model.seen_tools[0] == ["lookup", "fails"]


async def test_single_tool_round(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "lookup", "{}"), text("Done")]
    )
    service, _ = make_service(model, session_factory)
    events = await collect(service, conversation_id)
    assert events == [
        ToolStatus("c1", "lookup", "running", None),
        ToolStatus("c1", "lookup", "done", True),
        TextDelta("Done"),
    ]
    assert model.seen_tools[1] == ["lookup", "fails"]
    assert model.seen_tool_choice == [None, "none"]
    ai_msg, tool_msg = model.seen_inputs[1][-2:]
    assert isinstance(ai_msg, AIMessage) and ai_msg.tool_calls[0]["id"] == "c1"
    assert isinstance(tool_msg, ToolMessage) and tool_msg.tool_call_id == "c1"
    rows = await stored(session_factory)
    assert [r.role for r in rows] == ["user", "assistant"]  # ch07: tool steps are not persisted


async def test_preamble_text_kept(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[text("Let me check. ") + tool_call_chunks("c1", "lookup", "{}"), text("Done")]
    )
    service, _ = make_service(model, session_factory)
    events = await collect(service, conversation_id)
    assert events[0] == TextDelta("Let me check. ")
    rows = await stored(session_factory)
    assert [r.role for r in rows] == ["user", "assistant"]
    # The tool-calling step is not persisted (ch07 3.3), but its visible preamble is part of the stored answer.
    assert rows[1].content == "Let me check.\n\nDone"
    assert not rows[1].tool_calls


async def test_preamble_separated_from_final_answer(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[text("Let me check.") + tool_call_chunks("c1", "lookup", "{}"), text("Done")]
    )
    service, _ = make_service(model, session_factory)
    events = await collect(service, conversation_id)
    deltas = [e.text for e in events if isinstance(e, TextDelta)]
    assert deltas == ["Let me check.", "\n\n", "Done"]
    rows = await stored(session_factory)
    assert [r.content for r in rows[1:]] == ["Let me check.\n\nDone"]


async def test_no_separator_without_preamble(session_factory, conversation_id):
    model = ToolScriptedChatModel(responses=[tool_call_chunks("c1", "lookup", "{}"), text("Done")])
    service, _ = make_service(model, session_factory)
    events = await collect(service, conversation_id)
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Done"]


async def test_second_call_tool_calls_ignored(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "lookup", "{}"),
            tool_call_chunks("c2", "lookup", "{}") + text("Final"),
        ]
    )
    service, state = make_service(model, session_factory)
    events = await collect(service, conversation_id)
    assert state["lookup_calls"] == 1
    assert [s.call_id for s in statuses(events)] == ["c1", "c1"]
    rows = await stored(session_factory)
    assert [r.role for r in rows] == ["user", "assistant"]
    assert rows[-1].content == "Final"
    assert not rows[-1].tool_calls


async def test_markup_in_final_answer_is_an_error(session_factory, conversation_id):
    markup = "<｜｜DSML｜｜ calls>"
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "lookup", "{}"), text(markup)]
    )
    service, _ = make_service(model, session_factory)
    events = []
    with pytest.raises(EmptyReplyError):
        async for event in service.stream_turn(conversation_id, "hi", user_id="u1"):
            events.append(event)
    assert not [e for e in events if isinstance(e, TextDelta)]
    assert await stored(session_factory) == []


def test_has_tool_markup():
    assert has_tool_markup("<｜｜DSML｜｜ calls>")
    assert has_tool_markup("<｜tool_call_begin｜>")
    assert not has_tool_markup("Plain answer with | pipes and <b>tags</b>.")


async def test_two_tools_in_one_response(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "lookup", "{}", index=0) + tool_call_chunks("c2", "fails", "{}", index=1),
            text("Done"),
        ]
    )
    service, _ = make_service(model, session_factory)
    events = await collect(service, conversation_id)
    assert [(s.call_id, s.status) for s in statuses(events)] == [
        ("c1", "running"), ("c1", "done"), ("c2", "running"), ("c2", "done"),
    ]
    assert len(await stored(session_factory)) == 2


async def test_calls_over_limit_get_error(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "lookup", "{}", index=0) + tool_call_chunks("c2", "lookup", "{}", index=1),
            text("Done"),
        ]
    )
    service, state = make_service(model, session_factory, max_calls=1)
    events = await collect(service, conversation_id)
    done = [s for s in statuses(events) if s.status == "done"]
    assert [s.ok for s in done] == [True, False]
    tool_msgs = [m for m in model.seen_inputs[1] if isinstance(m, ToolMessage)]
    assert "Too many tool calls in one turn" in tool_msgs[1].content
    assert state["lookup_calls"] == 1


async def test_tool_failure_still_converges(session_factory, conversation_id):
    model = ToolScriptedChatModel(responses=[tool_call_chunks("c1", "fails", "{}"), text("Sorry")])
    service, _ = make_service(model, session_factory)
    events = await collect(service, conversation_id)
    assert statuses(events)[-1] == ToolStatus("c1", "fails", "done", False)
    assert events[-1] == TextDelta("Sorry")
    assert len(await stored(session_factory)) == 2


async def test_invalid_tool_args_fed_back(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "lookup", '{"x": '), text("Sorry")]
    )
    service, state = make_service(model, session_factory)
    events = await collect(service, conversation_id)
    assert statuses(events)[-1] == ToolStatus("c1", "lookup", "done", False)
    tool_msg = model.seen_inputs[1][-1]
    assert isinstance(tool_msg, ToolMessage)
    assert json.loads(tool_msg.content) == {"ok": False, "error": "Invalid tool arguments (not valid JSON)."}
    assert state["lookup_calls"] == 0
    assert events[-1] == TextDelta("Sorry")
    assert len(await stored(session_factory)) == 2


async def test_second_call_failure_persists_nothing(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "lookup", "{}"), text("Done")],
        fail_on_call=1,
    )
    service, _ = make_service(model, session_factory)
    with pytest.raises(RuntimeError, match="upstream boom"):
        await collect(service, conversation_id)
    assert await stored(session_factory) == []


async def test_empty_final_reply_raises(session_factory, conversation_id):
    model = ToolScriptedChatModel(responses=[tool_call_chunks("c1", "lookup", "{}"), text("")])
    service, _ = make_service(model, session_factory)
    with pytest.raises(EmptyReplyError):
        await collect(service, conversation_id)
    assert await stored(session_factory) == []


async def test_closed_early_persists_nothing(session_factory, conversation_id):
    model = ToolScriptedChatModel(responses=[tool_call_chunks("c1", "lookup", "{}"), text("Done")])
    service, _ = make_service(model, session_factory)
    gen = service.stream_turn(conversation_id, "Hi", user_id="u1")
    assert isinstance(await anext(gen), ToolStatus)
    await gen.aclose()
    assert await stored(session_factory) == []


async def test_history_loaded_from_db(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "lookup", "{}"), text("Done"), text("Again")]
    )
    service, _ = make_service(model, session_factory)
    await collect(service, conversation_id, "first")
    await collect(service, conversation_id, "second")
    seen = model.seen_inputs[2]
    assert HumanMessage("first") in seen
    # ch07: history from MySQL is transcript-only, so the earlier turn's tool steps are gone.
    assert not any(isinstance(m, AIMessage) and m.tool_calls for m in seen)
    assert not any(isinstance(m, ToolMessage) for m in seen)
    assert AIMessage("Done") in seen
    assert seen[-1] == HumanMessage("second")


async def test_markup_in_first_answer_without_tools_is_an_error(session_factory, conversation_id):
    model = ToolScriptedChatModel(responses=[text("<｜｜DSML｜｜ calls>")])
    service, _ = make_service(model, session_factory)
    events = []
    with pytest.raises(EmptyReplyError):
        async for event in service.stream_turn(conversation_id, "hi", user_id="u1"):
            events.append(event)
    assert not [e for e in events if isinstance(e, TextDelta)]
    assert await stored(session_factory) == []


async def test_valid_args_with_raw_newline_reach_the_tool(session_factory, conversation_id):
    received: list[str] = []

    class TextArgs(BaseModel):
        text: str
        context: Annotated[Any, InjectedToolArg]

    @tool(args_schema=TextArgs)
    async def echo(text: str, context: Any = None) -> dict:
        """Record the text."""
        received.append(text)
        return {"ok": True}

    registry = ToolRegistry(timeout_seconds=1, max_retries=0, backoff_seconds=0)
    registry.register(echo)
    # A raw (unescaped) newline inside the JSON string, as models emit in multi-line text.
    args_json = '{"text": "line one' + chr(10) + 'line two"}'
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "echo", args_json), text("Done")]
    )
    service = ChatService(
        model=model,
        registry=registry,
        prompt=build_chat_prompt("Acme", "Aria"),
        messages=MessageRepository(session_factory),
        session_factory=session_factory,
        history_token_budget=10_000,
        max_results=10,
        max_calls_per_turn=3,
    )
    events = await collect(service, conversation_id)
    assert received == ["line one" + chr(10) + "line two"]
    assert ToolStatus("c1", "echo", "done", True) in events


async def test_user_id_reaches_tool_context(session_factory, conversation_id):
    seen: list[Any] = []

    @tool(args_schema=NoArgs)
    async def whoami(context: Any = None) -> dict:
        """Record the caller."""
        seen.append(context)
        return {"ok": True}

    registry = ToolRegistry(timeout_seconds=1, max_retries=0, backoff_seconds=0)
    registry.register(whoami)
    model = ToolScriptedChatModel(responses=[tool_call_chunks("c1", "whoami", "{}"), text("Done")])
    service = ChatService(
        model=model,
        registry=registry,
        prompt=build_chat_prompt("Acme", "Aria"),
        messages=MessageRepository(session_factory),
        session_factory=session_factory,
        history_token_budget=10_000,
        max_results=10,
        max_calls_per_turn=3,
    )
    [e async for e in service.stream_turn(conversation_id, "Hi", user_id="customer-a")]
    assert seen[0].user_id == "customer-a"
    assert seen[0].conversation_id == conversation_id


# --- ch04: FAQ turns (renumbering, self-check, refusal, pool, citations) ---


def faq_args(question: str) -> str:
    return json.dumps({"question": question})


async def make_faq_service(session_factory, model, *, self_checker=None, reranker=None, min_rerank_score=0.5):
    emb, store = FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES), FakeVectorStore()
    await seed_kb(session_factory, emb, store)
    pipeline = make_fake_pipeline(
        session_factory, embedder=emb, store=store, reranker=reranker, min_rerank_score=min_rerank_score
    )
    registry, _ = make_registry()
    registry.register(query_faq)
    return ChatService(
        model=model,
        registry=registry,
        prompt=build_chat_prompt("Acme", "Aria"),
        messages=MessageRepository(session_factory),
        session_factory=session_factory,
        history_token_budget=10_000,
        max_results=10,
        max_calls_per_turn=3,
        knowledge=pipeline,
        self_checker=self_checker,
    )


def recording_checker(verdicts: dict[str, FaqCheck] | None = None):
    calls: list[tuple[str, list[str]]] = []

    async def check(raw_question, faq_calls):
        calls.append((raw_question, [c.call_id for c in faq_calls]))
        return {c.call_id: (verdicts or {}).get(c.call_id, FaqCheck(c.call_id, True, "ok")) for c in faq_calls}

    return check, calls


async def pool_rows(session_factory) -> list[LowConfidenceQuestion]:
    async with session_factory() as session:
        stmt = select(LowConfidenceQuestion).order_by(LowConfidenceQuestion.id)
        return list((await session.execute(stmt)).scalars())


SHIPPING = "How much does shipping cost?"
RETURNS = "What is your return policy?"
OFF_TOPIC = "Will it rain tomorrow?"


def faq_tool_messages(model, call: int = 1) -> list[ToolMessage]:
    return [m for m in model.seen_inputs[call] if isinstance(m, ToolMessage)]


async def test_faq_turn_emits_citations_before_end(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "query_faq", faq_args(SHIPPING), index=0)
            + tool_call_chunks("c2", "query_faq", faq_args(RETURNS), index=1),
            text("Shipping is free over $50 [1]. Returns within 30 days [4]."),
        ]
    )
    checker, checked = recording_checker()
    service = await make_faq_service(session_factory, model, self_checker=checker)
    events = await collect(service, conversation_id, "shipping cost and returns?")

    assert isinstance(events[-1], Citations)
    assert isinstance(events[-2], TextDelta)
    citations = events[-1].items
    assert [c.n for c in citations] == list(range(1, len(citations) + 1))
    assert checked == [("shipping cost and returns?", ["c1", "c2"])]

    # The follow-up ToolMessages carry the renumbered evidence (tool rows are not persisted in ch07).
    first, second = (json.loads(m.content)["items"] for m in faq_tool_messages(model))
    assert [c.to_dict() for c in citations] == first + second
    assert second[0]["n"] == len(first) + 1
    rows = await stored(session_factory)
    assert [r.role for r in rows] == ["user", "assistant"]
    assert await pool_rows(session_factory) == []


async def test_refusal_turn_persists_pool_row(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "query_faq", faq_args(OFF_TOPIC)), text("I cannot confirm that.")]
    )
    checker, checked = recording_checker()
    service = await make_faq_service(session_factory, model, self_checker=checker)
    events = await collect(service, conversation_id, "will it rain tmrw??")

    assert not [e for e in events if isinstance(e, Citations)]
    assert checked == []  # low confidence only: nothing for the self-check to judge
    rows = await pool_rows(session_factory)
    assert len(rows) == 1
    assert rows[0].raw_question == "will it rain tmrw??"
    assert rows[0].conversation_id == conversation_id
    assert rows[0].source == "retrieval_low_conf"
    assert rows[0].reason.startswith(f"{OFF_TOPIC}: top1 rerank score 0.00 < threshold 0.50")


async def test_self_check_refusal_persists_pool_row(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "query_faq", faq_args(SHIPPING), index=0)
            + tool_call_chunks("c2", "query_faq", faq_args(RETURNS), index=1),
            text("Shipping is free over $50 [1]."),
        ]
    )
    checker, _ = recording_checker({"c2": FaqCheck("c2", False, "Evidence does not answer it.")})
    service = await make_faq_service(session_factory, model, self_checker=checker)
    events = await collect(service, conversation_id, "shipping and returns?")

    first, second = (json.loads(m.content)["items"] for m in faq_tool_messages(model))
    # The refused call's evidence was shown to the model, so its numbers stay in the mapping.
    assert [c.to_dict() for c in events[-1].items] == first + second
    assert isinstance(model.seen_inputs[1][-1], SystemMessage)
    assert RETURNS in model.seen_inputs[1][-1].content
    rows = await pool_rows(session_factory)
    assert [(r.source, r.reason) for r in rows] == [("self_check", f"{RETURNS}: Evidence does not answer it.")]


async def test_citation_numbers_match_tool_messages_with_refused_middle_call(session_factory, conversation_id):
    payment = "Which payment methods do you accept?"
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "query_faq", faq_args(SHIPPING), index=0)
            + tool_call_chunks("c2", "query_faq", faq_args(RETURNS), index=1)
            + tool_call_chunks("c3", "query_faq", faq_args(payment), index=2),
            text("Shipping is free over $50 [1]."),
        ]
    )
    checker, _ = recording_checker({"c2": FaqCheck("c2", False, "Not covered.")})
    service = await make_faq_service(session_factory, model, self_checker=checker)
    events = await collect(service, conversation_id, "shipping, returns and payment?")

    seen_ns = [i["n"] for m in faq_tool_messages(model) for i in json.loads(m.content)["items"]]
    cited_ns = [c.n for c in events[-1].items]
    assert set(seen_ns) == set(cited_ns)
    assert cited_ns == list(range(1, len(seen_ns) + 1))  # contiguous: no gap for the refused middle call


async def test_aborted_refusal_turn_writes_no_pool_row(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "query_faq", faq_args(OFF_TOPIC)),
            [AIMessageChunk(content="I cannot "), AIMessageChunk(content="confirm that.")],
        ],
        fail_on_call=1,
    )
    service = await make_faq_service(session_factory, model)
    with pytest.raises(RuntimeError, match="upstream boom"):
        await collect(service, conversation_id, "will it rain?")
    assert await pool_rows(session_factory) == []
    assert await stored(session_factory) == []


async def test_tool_error_writes_no_pool_row(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "query_faq", faq_args(SHIPPING)), text("The FAQ is down, sorry.")]
    )
    checker, checked = recording_checker()
    service = await make_faq_service(
        session_factory, model, self_checker=checker, reranker=FakeReranker(fail=True)
    )
    events = await collect(service, conversation_id, "shipping cost?")
    assert ToolStatus("c1", "query_faq", "done", False) in events
    assert json.loads(faq_tool_messages(model)[0].content)["ok"] is False
    assert checked == []
    assert not [e for e in events if isinstance(e, Citations)]
    assert await pool_rows(session_factory) == []
    assert len(await stored(session_factory)) == 2


async def test_refusal_instruction_not_persisted(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "query_faq", faq_args(OFF_TOPIC)), text("I cannot confirm that.")]
    )
    service = await make_faq_service(session_factory, model)
    await collect(service, conversation_id, "will it rain?")

    follow_up = model.seen_inputs[1]
    assert isinstance(follow_up[-1], SystemMessage)
    assert OFF_TOPIC in follow_up[-1].content
    assert isinstance(follow_up[-2], ToolMessage)
    rows = await stored(session_factory)
    assert [r.role for r in rows] == ["user", "assistant"]
    history = await MessageRepository(session_factory).load_history(conversation_id)
    assert len(history) == 2
    assert not any(isinstance(m, SystemMessage) for m in history)


async def test_no_self_check_without_faq(session_factory, conversation_id):
    model = ToolScriptedChatModel(responses=[tool_call_chunks("c1", "lookup", "{}"), text("Done")])
    checker, checked = recording_checker()
    service = await make_faq_service(session_factory, model, self_checker=checker)
    events = await collect(service, conversation_id)
    assert checked == []
    assert not [e for e in events if isinstance(e, Citations)]
    assert not any(isinstance(m, SystemMessage) for m in model.seen_inputs[1][1:])
    assert await pool_rows(session_factory) == []


async def test_earlier_turn_citations_do_not_collide_with_this_turn(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "query_faq", faq_args(SHIPPING)),
            text("Shipping is free over $50 [2]."),
            tool_call_chunks("c2", "query_faq", faq_args(RETURNS)),
            text("Returns within 30 days [1]."),
        ]
    )
    service = await make_faq_service(session_factory, model)
    await collect(service, conversation_id, "shipping cost?")
    events = await collect(service, conversation_id, "and returns?")

    # ch07: the earlier turn's tool steps are not in the DB history, only its final answer.
    assert not any(isinstance(m, ToolMessage) for m in model.seen_inputs[2])
    for seen in (model.seen_inputs[2], model.seen_inputs[3]):
        old_answers = [m for m in seen if isinstance(m, AIMessage) and not m.tool_calls]
        assert [m.content for m in old_answers] == ["Shipping is free over $50."]

    # This turn's evidence is numbered from 1 and the citations event maps it.
    current = json.loads(faq_tool_messages(model, 3)[-1].content)["items"]
    assert [i["n"] for i in current] == list(range(1, len(current) + 1))
    assert [c.n for c in events[-1].items] == [i["n"] for i in current]

    rows = await stored(session_factory)
    assert [r.role for r in rows] == ["user", "assistant", "user", "assistant"]
    assert any(r.content == "Shipping is free over $50 [2]." for r in rows)
