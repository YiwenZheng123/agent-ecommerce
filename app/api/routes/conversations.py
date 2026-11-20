import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import StringConstraints
from sqlalchemy.exc import InterfaceError, OperationalError

from app.api.deps import get_conversation_repository, get_message_repository
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.schemas.chat import ConversationItem, TranscriptMessage

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

_UNAVAILABLE_DETAIL = "Database unavailable. Please try again later."

# Same rule as the request bodies (app/schemas/chat.py): stripped, then 1..64 chars.
UserId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64), Query()]


@router.get("/conversations", response_model=list[ConversationItem])
async def list_conversations(
    user_id: UserId,
    repo: Annotated[ConversationRepository, Depends(get_conversation_repository)],
) -> list[dict]:
    try:
        return await repo.list_for_user(user_id)
    except (OperationalError, InterfaceError):
        logger.exception("Database unavailable while listing conversations")
        raise HTTPException(503, _UNAVAILABLE_DETAIL) from None


@router.get("/conversations/{conversation_id}/messages", response_model=list[TranscriptMessage])
async def conversation_messages(
    conversation_id: Annotated[int, Path(ge=1)],
    user_id: UserId,
    repo: Annotated[ConversationRepository, Depends(get_conversation_repository)],
    messages: Annotated[MessageRepository, Depends(get_message_repository)],
) -> list[dict]:
    try:
        owned = await repo.get_owned(conversation_id, user_id)
        if owned is None:
            raise HTTPException(404, "Conversation not found.")
        return await messages.list_transcript(owned)
    except (OperationalError, InterfaceError):
        logger.exception("Database unavailable while loading conversation transcript")
        raise HTTPException(503, _UNAVAILABLE_DETAIL) from None
