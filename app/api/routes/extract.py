from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_extract_service
from app.schemas.extraction import AfterSalesTicket, ExtractRequest
from app.services.extract_service import ExtractionError, ExtractService

router = APIRouter(prefix="/api")


@router.post("/extract", response_model=AfterSalesTicket)
async def extract(
    request: ExtractRequest,
    service: Annotated[ExtractService, Depends(get_extract_service)],
) -> AfterSalesTicket:
    try:
        return await service.extract(request.text)
    except ExtractionError as exc:
        raise HTTPException(
            status_code=502,
            detail="Failed to extract after-sales details from the upstream model.",
        ) from exc
