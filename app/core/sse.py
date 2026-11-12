from fastapi.sse import ServerSentEvent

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


def done_event(conversation_id: int) -> ServerSentEvent:
    return ServerSentEvent(event="done", data={"conversation_id": conversation_id})


def error_event(message: str) -> ServerSentEvent:
    return ServerSentEvent(event="error", data={"error": message})
