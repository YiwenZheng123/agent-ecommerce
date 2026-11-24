"""Human review of the flywheel's review_queue (spec 4): list, detail, approve (into the KB), reject."""

import logging
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path

from app.api.deps import get_eval_scheduler, get_knowledge_service, get_review_repository
from app.api.routes.kb import BUSY_DETAIL, _errors, vectorize_after
from app.flywheel.eval_scheduler import EvalScheduler
from app.knowledge.service import KbBusyError, KnowledgeService
from app.repositories.review import APPROVED, PENDING, REJECTED, ReviewRepository
from app.schemas.review import ApproveRequest

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/review")

NOT_FOUND_DETAIL = "Review item not found."
NOT_PENDING_DETAIL = "Review item is no longer pending."

Repo = Annotated[ReviewRepository, Depends(get_review_repository)]
ReviewId = Annotated[int, Path(ge=1)]


def faq_text(question: str, answer: str) -> str:
    """The ch03 manual FAQ entry for an approved answer."""
    return f"# Flywheel answers\n\n## {question}\n\n{answer}\n"


@router.get("/eval-runs")
async def eval_runs(repo: Repo) -> list[dict]:
    return await repo.eval_runs()


@router.get("/queue")
async def queue(repo: Repo, status: Literal["待审", "通过", "驳回"] | None = None) -> list[dict]:
    return await repo.list_queue(status)


@router.get("/queue/{review_id}")
async def detail(repo: Repo, review_id: ReviewId) -> dict:
    row = await repo.detail(review_id)
    if row is None:
        raise HTTPException(404, NOT_FOUND_DETAIL)
    return row


@router.post("/queue/{review_id}/approve")
async def approve(
    repo: Repo,
    service: Annotated[KnowledgeService, Depends(get_knowledge_service)],
    scheduler: Annotated[EvalScheduler | None, Depends(get_eval_scheduler)],
    review_id: ReviewId,
    request: ApproveRequest,
) -> dict:
    row = await repo.detail(review_id)
    if row is None:
        raise HTTPException(404, NOT_FOUND_DETAIL)
    if row["review_status"] != PENDING:  # checked before any write: a double click must not ingest twice
        raise HTTPException(409, NOT_PENDING_DETAIL)
    question = request.normalized_question or row["normalized_question"]
    text = faq_text(question, request.approved_answer)
    with _errors():
        # Vectorize separately: once the rows are saved, a Milvus outage is a note, not an error.
        try:
            ingest = await service.add_manual(text, "faq", vectorize=False)
        except KbBusyError:
            # 503, not _errors()'s 409: the row is still pending, the page must not say "already reviewed".
            raise HTTPException(503, BUSY_DETAIL) from None
    with _errors():  # MySQL errors still map to 503
        result, note = await vectorize_after(service)
    with _errors():  # a MySQL blip here is 503 too, not a 500
        updated = await repo.set_status(
            review_id, PENDING, APPROVED, request.approved_answer, normalized_question=request.normalized_question
        )
    if not updated:
        raise HTTPException(409, NOT_PENDING_DETAIL)
    vectorized = result is not None and note is None
    logger.info("review approved id=%s inserted=%s vectorized=%s", review_id, ingest.inserted, vectorized)
    if vectorized and scheduler is not None:
        scheduler.request_retrieval_run()
    return {
        "status": APPROVED,
        "inserted": ingest.inserted,
        "duplicates": ingest.duplicates,
        "vectorized": vectorized,
        "note": note,
    }


@router.post("/queue/{review_id}/reject")
async def reject(repo: Repo, review_id: ReviewId) -> dict:
    if not await repo.set_status(review_id, PENDING, REJECTED, None):
        if await repo.detail(review_id) is None:
            raise HTTPException(404, NOT_FOUND_DETAIL)
        raise HTTPException(409, NOT_PENDING_DETAIL)
    return {"status": REJECTED}
