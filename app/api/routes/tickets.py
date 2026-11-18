import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path
from sqlalchemy.exc import InterfaceError, OperationalError

from app.api.deps import get_conversation_repository, get_graph_runner
from app.graph.runner import GraphRunner
from app.repositories.conversations import ConversationRepository
from app.schemas.chat import RefundTicketRequest, RefundTicketResponse, TicketRequest, TicketResponse
from app.tools.registry import TIMEOUT_MESSAGE, UNAVAILABLE_MESSAGE

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

_UNAVAILABLE_DETAIL = "Database unavailable. Please try again later."


async def _require_owned(repo: ConversationRepository, conversation_id: int, user_id: str) -> None:
    try:
        owned = await repo.get_owned(conversation_id, user_id)
    except (OperationalError, InterfaceError):
        logger.exception("Database unavailable while checking conversation ownership")
        raise HTTPException(503, _UNAVAILABLE_DETAIL) from None
    if owned is None:
        raise HTTPException(404, "Conversation not found.")


@router.post("/conversations/{conversation_id}/tickets", response_model=TicketResponse)
async def create_ticket(
    conversation_id: Annotated[int, Path(ge=1)],
    request: TicketRequest,
    repo: Annotated[ConversationRepository, Depends(get_conversation_repository)],
    runner: Annotated[GraphRunner, Depends(get_graph_runner)],
) -> TicketResponse:
    await _require_owned(repo, conversation_id, request.user_id)
    outcome = await runner.create_ticket(conversation_id, request.user_id)
    if outcome.status == "no_option":
        raise HTTPException(409, "No ticket option is available for this conversation.")
    if outcome.status == "failed":
        if outcome.error in (UNAVAILABLE_MESSAGE, TIMEOUT_MESSAGE):
            raise HTTPException(503, _UNAVAILABLE_DETAIL)
        raise HTTPException(422, outcome.error or "The ticket could not be created.")
    if outcome.ticket_no is None or outcome.ticket_type is None:
        logger.error("Ticket outcome %s is missing its ticket fields", outcome.status)
        raise HTTPException(500, "The ticket could not be created.")
    return TicketResponse(ticket_no=outcome.ticket_no, ticket_type=outcome.ticket_type, existing=outcome.existing)


@router.post("/conversations/{conversation_id}/refund-tickets", response_model=RefundTicketResponse)
async def create_refund_ticket(
    conversation_id: Annotated[int, Path(ge=1)],
    request: RefundTicketRequest,
    repo: Annotated[ConversationRepository, Depends(get_conversation_repository)],
    runner: Annotated[GraphRunner, Depends(get_graph_runner)],
) -> RefundTicketResponse:
    await _require_owned(repo, conversation_id, request.user_id)
    outcome = await runner.create_refund_ticket(conversation_id, request.user_id, request.reason, request.note)
    if outcome.status == "no_option":
        raise HTTPException(409, "No refund option is available for this conversation.")
    if outcome.status == "failed":
        if outcome.error in (UNAVAILABLE_MESSAGE, TIMEOUT_MESSAGE):
            raise HTTPException(503, _UNAVAILABLE_DETAIL)
        raise HTTPException(422, outcome.error or "The refund ticket could not be created.")
    if outcome.ticket_no is None:
        logger.error("Refund ticket outcome %s is missing its ticket number", outcome.status)
        raise HTTPException(500, "The refund ticket could not be created.")
    return RefundTicketResponse(ticket_no=outcome.ticket_no, existing=outcome.existing)
