from fastapi.sse import ServerSentEvent

from app.graph.runner import OrderPicker
from app.knowledge.citations import Citation
from app.services.chat_service import ToolStatus


def conversation_event(conversation_id: int) -> ServerSentEvent:
    return ServerSentEvent(event="conversation", data={"conversation_id": conversation_id})


def delta_event(text: str) -> ServerSentEvent:
    return ServerSentEvent(data={"delta": text})


def tool_event(status: ToolStatus) -> ServerSentEvent:
    return ServerSentEvent(
        event="tool",
        data={
            "call_id": status.call_id,
            "name": status.name,
            "status": status.status,
            "ok": status.ok,
        },
    )


def citations_event(items: list[Citation]) -> ServerSentEvent:
    return ServerSentEvent(
        event="citations",
        data={
            "citations": [
                {"n": c.n, "chunk_id": c.chunk_id, "section_path": c.section_path, "question": c.question}
                for c in items
            ]
        },
    )


def options_event(options: list[str]) -> ServerSentEvent:
    return ServerSentEvent(event="options", data={"options": options})


def order_picker_event(picker: OrderPicker) -> ServerSentEvent:
    return ServerSentEvent(
        event="order_picker",
        data={"orders": picker.orders, "allow_policy_only": picker.allow_policy_only, "reason": picker.reason},
    )


def done_event(conversation_id: int, paused: bool = False, message_id: int | None = None) -> ServerSentEvent:
    """`paused` tells the client the turn stopped at the order picker rather than finished; `message_id` names
    the turn's last assistant message (for feedback) and is left out when there is none."""
    data: dict = {"conversation_id": conversation_id, "paused": paused}
    if message_id is not None:
        data["message_id"] = message_id
    return ServerSentEvent(event="done", data=data)


def error_event(message: str) -> ServerSentEvent:
    return ServerSentEvent(event="error", data={"error": message})
