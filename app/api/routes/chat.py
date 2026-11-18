import logging
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.api.deps import get_graph_runner, resolve_conversation
from app.core.sse import (
    citations_event,
    conversation_event,
    delta_event,
    done_event,
    error_event,
    options_event,
    tool_event,
)
from app.graph.runner import GraphRunner, Options
from app.schemas.chat import ChatRequest
from app.services.chat_service import Citations, TextDelta, ToolStatus

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

UPSTREAM_ERROR_MESSAGE = "Upstream model request failed. Please try again later."


@router.post("/chat/stream", response_class=EventSourceResponse)
async def chat_stream(
    request: ChatRequest,
    conversation_id: Annotated[int, Depends(resolve_conversation)],
    runner: Annotated[GraphRunner, Depends(get_graph_runner)],
) -> AsyncIterator[ServerSentEvent]:
    yield conversation_event(conversation_id)
    try:
        async for event in runner.stream_turn(
            conversation_id, request.message, user_id=request.user_id
        ):
            if isinstance(event, TextDelta):
                yield delta_event(event.text)
            elif isinstance(event, ToolStatus):
                yield tool_event(event)
            elif isinstance(event, Citations):
                yield citations_event(event.items)
            elif isinstance(event, Options):
                yield options_event(event.options)
    except Exception:
        logger.exception("Chat stream failed for conversation %s", conversation_id)
        yield error_event(UPSTREAM_ERROR_MESSAGE)
        return
    yield done_event(conversation_id)
