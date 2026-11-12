import json
from typing import Annotated, Any

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel
from sqlalchemy import select

from app.db.models import Message
from app.prompts.customer_service import build_chat_prompt
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.services.chat_service import (
    ChatService,
    EmptyReplyError,
    TextDelta,
    ToolStatus,
    has_tool_markup,
)
from app.tools.registry import ToolRegistry
from tests.fakes import ToolScriptedChatModel, tool_call_chunks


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
    assert [r.role for r in rows] == ["user", "assistant", "tool", "assistant"]


async def test_preamble_text_kept(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[text("Let me check. ") + tool_call_chunks("c1", "lookup", "{}"), text("Done")]
    )
    service, _ = make_service(model, session_factory)
    events = await collect(service, conversation_id)
    assert events[0] == TextDelta("Let me check. ")
    rows = await stored(session_factory)
    assert rows[1].role == "assistant"
    assert rows[1].content == "Let me check. "
    assert rows[1].tool_calls


async def test_preamble_separated_from_final_answer(session_factory, conversation_id):
    model = ToolScriptedChatModel(
        responses=[text("Let me check.") + tool_call_chunks("c1", "lookup", "{}"), text("Done")]
    )
    service, _ = make_service(model, session_factory)
    events = await collect(service, conversation_id)
    deltas = [e.text for e in events if isinstance(e, TextDelta)]
    assert deltas == ["Let me check.", "\n\n", "Done"]
    rows = await stored(session_factory)
    assert rows[1].content == "Let me check."
    assert rows[-1].content == "Done"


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
    assert [r.role for r in rows] == ["user", "assistant", "tool", "assistant"]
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
    assert len(await stored(session_factory)) == 5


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
    assert len(await stored(session_factory)) == 4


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
    assert len(await stored(session_factory)) == 4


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
    assert any(isinstance(m, AIMessage) and m.tool_calls for m in seen)
    assert any(isinstance(m, ToolMessage) for m in seen)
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
