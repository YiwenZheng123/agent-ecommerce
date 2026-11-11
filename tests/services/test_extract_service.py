from unittest.mock import MagicMock

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableLambda

from app.schemas.extraction import AfterSalesTicket, RequestType
from app.services.extract_service import (
    ExtractionError,
    ExtractService,
    build_extraction_chain,
)

TICKET = AfterSalesTicket(
    order_id="A1",
    request_type=RequestType.refund_only,
    expected_solution="Refund.",
    reason=None,
    missing_fields=[],
)


async def test_returns_ticket_from_chain():
    service = ExtractService(RunnableLambda(lambda _: TICKET))
    assert await service.extract("text") is TICKET


async def test_chain_exception_becomes_extraction_error():
    def boom(_):
        raise RuntimeError("upstream down")

    service = ExtractService(RunnableLambda(boom))
    with pytest.raises(ExtractionError) as info:
        await service.extract("text")
    assert isinstance(info.value.__cause__, RuntimeError)


async def test_non_ticket_result_becomes_extraction_error():
    service = ExtractService(RunnableLambda(lambda _: None))
    with pytest.raises(ExtractionError):
        await service.extract("text")


def test_build_chain_passes_method():
    model = MagicMock(spec=BaseChatModel)
    build_extraction_chain(model, "function_calling")
    model.with_structured_output.assert_called_once_with(
        AfterSalesTicket, method="function_calling"
    )
