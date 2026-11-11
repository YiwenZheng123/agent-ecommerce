import logging
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.api.deps import get_chat_service
from app.core.sse import delta_event, done_event, error_event
from app.schemas.chat import ChatRequest
from app.services.chat_service import ChatService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

UPSTREAM_ERROR_MESSAGE = "Upstream model request failed. Please try again later."


@router.post("/chat/stream", response_class=EventSourceResponse)
async def chat_stream(
    request: ChatRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> AsyncIterator[ServerSentEvent]:
    try:
        async for text in service.stream_reply(request.session_id, request.message):
            yield delta_event(text)
    except Exception:
        logger.exception("Chat stream failed for session %s", request.session_id)
        yield error_event(UPSTREAM_ERROR_MESSAGE)
        return
    yield done_event(request.session_id)
