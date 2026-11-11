from fastapi.sse import ServerSentEvent


def delta_event(text: str) -> ServerSentEvent:
    return ServerSentEvent(data={"delta": text})


def done_event(session_id: str) -> ServerSentEvent:
    return ServerSentEvent(event="done", data={"session_id": session_id})


def error_event(message: str) -> ServerSentEvent:
    return ServerSentEvent(event="error", data={"error": message})
