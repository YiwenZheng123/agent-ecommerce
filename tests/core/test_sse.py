from app.core.sse import (
    citations_event,
    conversation_event,
    delta_event,
    done_event,
    error_event,
    order_picker_event,
    tool_event,
)
from app.graph.runner import OrderPicker
from app.knowledge.citations import Citation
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
    assert e.data == {"conversation_id": 7, "paused": False}
    assert done_event(7, paused=True).data == {"conversation_id": 7, "paused": True}


def test_order_picker_event():
    orders = [{"order_id": "1003", "status": "delivered", "items": []}]
    e = order_picker_event(OrderPicker(orders, True, "not_found"))
    assert e.event == "order_picker"
    assert e.data == {"orders": orders, "allow_policy_only": True, "reason": "not_found"}


def test_error_event():
    e = error_event("boom")
    assert e.event == "error"
    assert e.data == {"error": "boom"}


def test_citations_event_shape():
    e = citations_event(
        [
            Citation(1, 11, "Delivery", "How much is shipping?", "Free over $50."),
            Citation(2, 12, None, "Q?", "A"),
        ]
    )
    assert e.event == "citations"
    assert e.data == {
        "citations": [
            {"n": 1, "chunk_id": 11, "section_path": "Delivery", "question": "How much is shipping?"},
            {"n": 2, "chunk_id": 12, "section_path": None, "question": "Q?"},
        ]
    }
