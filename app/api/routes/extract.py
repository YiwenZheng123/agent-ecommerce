import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_extract_service
from app.schemas.extraction import AfterSalesTicket, ExtractRequest
from app.services.extract_service import ExtractionError, ExtractService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")


@router.post("/extract", response_model=AfterSalesTicket)
async def extract(
    request: ExtractRequest,
    service: Annotated[ExtractService, Depends(get_extract_service)],
) -> AfterSalesTicket:
    try:
        return await service.extract(request.text)
    except ExtractionError as exc:
        logger.error(
            "Extraction failed: %s: %s", type(exc.__cause__).__name__, exc.__cause__
        )
        raise HTTPException(
            status_code=502,
            detail="Failed to extract after-sales details from the upstream model.",
        ) from exc
