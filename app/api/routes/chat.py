import logging
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.api.deps import (
    NO_PENDING_SELECTION_DETAIL,
    check_user_input_length,
    ORDER_NOT_OFFERED_DETAIL,
    get_graph_runner,
    resolve_conversation,
    resolve_pending_selection,
)
from app.core.sse import (
    citations_event,
    conversation_event,
    delta_event,
    done_event,
    error_event,
    options_event,
    order_picker_event,
    tool_event,
)
from app.graph.runner import GraphEvent, GraphRunner, NoPendingSelection, Options, OrderNotOffered, OrderPicker, Paused, TurnDone
from app.schemas.chat import ChatRequest, ResumeRequest
from app.services.chat_service import Citations, TextDelta, ToolStatus

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

UPSTREAM_ERROR_MESSAGE = "Upstream model request failed. Please try again later."


async def _frames(conversation_id: int, events: AsyncIterator[GraphEvent]) -> AsyncIterator[ServerSentEvent]:
    """The SSE contract shared by /chat/stream and /chat/resume: conversation, events, then done or error."""
    yield conversation_event(conversation_id)
    paused = False
    message_id: int | None = None
    try:
        # aclosing: a disconnected client closes the runner stream, which stops the run and frees the lock.
        async with aclosing(events):
            async for event in events:
                if isinstance(event, TextDelta):
                    yield delta_event(event.text)
                elif isinstance(event, ToolStatus):
                    yield tool_event(event)
                elif isinstance(event, Citations):
                    yield citations_event(event.items)
                elif isinstance(event, Options):
                    yield options_event(event.options)
                elif isinstance(event, OrderPicker):
                    yield order_picker_event(event)
                elif isinstance(event, Paused):
                    paused = True
                elif isinstance(event, TurnDone):
                    message_id = event.message_id
    except NoPendingSelection:  # lost a race with another turn after the pre-check
        yield error_event(NO_PENDING_SELECTION_DETAIL)
        return
    except OrderNotOffered:
        yield error_event(ORDER_NOT_OFFERED_DETAIL)
        return
    except Exception:
        logger.exception("Chat stream failed for conversation %s", conversation_id)
        yield error_event(UPSTREAM_ERROR_MESSAGE)
        return
    yield done_event(conversation_id, paused, message_id)


@router.post("/chat/stream", response_class=EventSourceResponse, dependencies=[Depends(check_user_input_length)])
async def chat_stream(
    request: ChatRequest,
    conversation_id: Annotated[int, Depends(resolve_conversation)],
    runner: Annotated[GraphRunner, Depends(get_graph_runner)],
) -> AsyncIterator[ServerSentEvent]:
    events = runner.stream_turn(conversation_id, request.message, user_id=request.user_id)
    async with aclosing(_frames(conversation_id, events)) as frames:
        async for frame in frames:
            yield frame


@router.post("/chat/resume", response_class=EventSourceResponse)
async def chat_resume(
    request: ResumeRequest,
    conversation_id: Annotated[int, Depends(resolve_pending_selection)],
    runner: Annotated[GraphRunner, Depends(get_graph_runner)],
) -> AsyncIterator[ServerSentEvent]:
    events = runner.resume_turn(conversation_id, request.order_id, user_id=request.user_id)
    async with aclosing(_frames(conversation_id, events)) as frames:
        async for frame in frames:
            yield frame
