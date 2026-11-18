from fastapi.sse import ServerSentEvent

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


def done_event(conversation_id: int) -> ServerSentEvent:
    return ServerSentEvent(event="done", data={"conversation_id": conversation_id})


def error_event(message: str) -> ServerSentEvent:
    return ServerSentEvent(event="error", data={"error": message})
