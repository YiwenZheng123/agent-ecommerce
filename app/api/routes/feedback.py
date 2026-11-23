import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path
from sqlalchemy.exc import InterfaceError, OperationalError

from app.api.deps import (
    _owned_conversation,
    get_conversation_repository,
    get_flywheel,
    get_graph_runner,
    get_message_repository,
    get_tracing,
)
from app.flywheel.service import Flywheel
from app.graph.runner import GraphRunner
from app.observability.langfuse import Tracing
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import LowConfidenceRow, MessageRepository
from app.schemas.chat import FeedbackRequest, FeedbackResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

_UNAVAILABLE_DETAIL = "Database unavailable. Please try again later."


@router.post("/conversations/{conversation_id}/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    conversation_id: Annotated[int, Path(ge=1)],
    request: FeedbackRequest,
    repo: Annotated[ConversationRepository, Depends(get_conversation_repository)],
    messages: Annotated[MessageRepository, Depends(get_message_repository)],
    runner: Annotated[GraphRunner, Depends(get_graph_runner)],
    flywheel: Annotated[Flywheel | None, Depends(get_flywheel)],
    tracing: Annotated[Tracing, Depends(get_tracing)],
) -> FeedbackResponse:
    await _owned_conversation(repo, conversation_id, request.user_id)
    try:
        if not await messages.is_assistant_message(conversation_id, request.message_id):
            raise HTTPException(404, "Message not found.")
        if request.rating == "up":
            logger.info("feedback up conversation=%s message=%s", conversation_id, request.message_id)
            return FeedbackResponse(pooled=False, pool_id=None)
        existing = await messages.find_feedback_row(conversation_id, request.message_id)
        if existing is not None:
            return FeedbackResponse(pooled=False, pool_id=existing)
        question = await messages.find_turn_question(conversation_id, request.message_id)
        if question is None:
            raise HTTPException(404, "Message not found.")
        snapshot = await runner.snapshot_for_message(conversation_id, request.message_id)
        pool_id = await messages.add_pool_row(
            conversation_id,
            LowConfidenceRow(question, "user_feedback", f"message_id={request.message_id}", snapshot),
        )
    except (OperationalError, InterfaceError):
        logger.exception("Database unavailable while recording feedback")
        raise HTTPException(503, _UNAVAILABLE_DETAIL) from None
    logger.info(
        "feedback down pooled conversation=%s message=%s pool_id=%s", conversation_id, request.message_id, pool_id
    )
    if flywheel is not None:
        flywheel.schedule([pool_id])
    if tracing.enabled:
        # Best effort: both calls swallow their own errors, so the 👎 is recorded either way.
        trace_id = await runner.trace_for_message(conversation_id, request.message_id)
        if trace_id is not None:
            tracing.score_feedback(trace_id, 0)
    return FeedbackResponse(pooled=True, pool_id=pool_id)
