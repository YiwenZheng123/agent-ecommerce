import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.memory.store import InMemorySessionStore
from app.prompts.customer_service import build_chat_prompt
from app.services.chat_service import ChatService, EmptyReplyError
from tests.fakes import ScriptedChatModel

SID = "s1"


def make_service(model, store=None, budget=10_000, token_counter=None):
    store = store if store is not None else InMemorySessionStore()
    kwargs = {"token_counter": token_counter} if token_counter else {}
    service = ChatService(
        model=model,
        store=store,
        prompt=build_chat_prompt("Acme", "Aria"),
        history_token_budget=budget,
        **kwargs,
    )
    return service, store


async def collect(service, message="Hi", sid=SID):
    return [part async for part in service.stream_reply(sid, message)]


async def test_streams_chunks_in_order():
    service, _ = make_service(ScriptedChatModel(chunks=["Hel", "lo", "!"]))
    assert await collect(service) == ["Hel", "lo", "!"]


async def test_skips_empty_chunks():
    service, _ = make_service(ScriptedChatModel(chunks=["", "Hi", ""]))
    assert await collect(service) == ["Hi"]


async def test_writes_history_after_success():
    service, store = make_service(ScriptedChatModel(chunks=["Hel", "lo", "!"]))
    await collect(service, "Hey there")
    assert store.get(SID) == [HumanMessage("Hey there"), AIMessage("Hello!")]


async def test_second_turn_sees_first_turn():
    model = ScriptedChatModel(chunks=["Hello!"])
    service, _ = make_service(model)
    await collect(service, "first")
    await collect(service, "second")
    seen = model.seen_inputs[-1]
    assert HumanMessage("first") in seen
    assert AIMessage("Hello!") in seen
    assert seen[-1] == HumanMessage("second")


async def test_error_mid_stream_does_not_write_history():
    model = ScriptedChatModel(chunks=["a", "b", "c"], fail_after=1)
    service, store = make_service(model)
    gen = service.stream_reply(SID, "Hi")
    assert await anext(gen) == "a"
    with pytest.raises(RuntimeError, match="upstream boom"):
        await anext(gen)
    assert store.get(SID) == []


async def test_early_close_does_not_write_history():
    service, store = make_service(ScriptedChatModel(chunks=["a", "b", "c"]))
    gen = service.stream_reply(SID, "Hi")
    assert await anext(gen) == "a"
    await gen.aclose()
    assert store.get(SID) == []


async def test_history_is_trimmed_to_budget():
    store = InMemorySessionStore()
    old = []
    for i in range(3):
        old += [HumanMessage(f"q{i}"), AIMessage(f"a{i}")]
    store.append(SID, old)
    model = ScriptedChatModel(chunks=["ok"])
    service, _ = make_service(model, store=store, budget=2, token_counter=len)
    await collect(service, "now")
    seen = model.seen_inputs[-1]
    # system, then the 2 most recent history messages, then this turn's human message
    assert seen[1:-1] == [HumanMessage("q2"), AIMessage("a2")]
    assert seen[-1] == HumanMessage("now")


async def test_empty_reply_raises_and_does_not_write_history():
    service, store = make_service(ScriptedChatModel(chunks=["", ""]))
    with pytest.raises(EmptyReplyError):
        await collect(service)
    assert store.get(SID) == []
