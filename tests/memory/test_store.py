from langchain_core.messages import AIMessage, HumanMessage

from app.memory.store import InMemorySessionStore


def test_unknown_session_returns_empty():
    assert InMemorySessionStore().get("nope") == []


def test_append_then_get():
    store = InMemorySessionStore()
    msgs = [HumanMessage("hi"), AIMessage("hello")]
    store.append("s1", msgs)
    assert store.get("s1") == msgs
    store.append("s1", [HumanMessage("more")])
    assert len(store.get("s1")) == 3


def test_sessions_are_isolated():
    store = InMemorySessionStore()
    store.append("a", [HumanMessage("hi")])
    assert store.get("b") == []


def test_get_returns_copy():
    store = InMemorySessionStore()
    store.append("a", [HumanMessage("hi")])
    store.get("a").append(AIMessage("injected"))
    assert len(store.get("a")) == 1
