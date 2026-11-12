from app.core.sse import (
    conversation_event,
    delta_event,
    done_event,
    error_event,
    tool_event,
)
from app.services.chat_service import ToolStatus


def test_delta_event():
    e = delta_event("Hello")
    assert e.event is None
    assert e.data == {"delta": "Hello"}


def test_conversation_event():
    e = conversation_event(7)
    assert e.event == "conversation"
    assert e.data == {"conversation_id": 7}


def test_tool_event_running():
    e = tool_event(ToolStatus("c1", "query_order", "running", None))
    assert e.event == "tool"
    assert e.data == {"call_id": "c1", "name": "query_order", "status": "running", "ok": None}


def test_tool_event_done():
    e = tool_event(ToolStatus("c1", "query_order", "done", True))
    assert e.event == "tool"
    assert e.data == {"call_id": "c1", "name": "query_order", "status": "done", "ok": True}


def test_done_event():
    e = done_event(7)
    assert e.event == "done"
    assert e.data == {"conversation_id": 7}


def test_error_event():
    e = error_event("boom")
    assert e.event == "error"
    assert e.data == {"error": "boom"}
