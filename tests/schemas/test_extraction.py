import pytest
from pydantic import ValidationError

from app.schemas.extraction import AfterSalesTicket, ExtractRequest, RequestType


def test_ticket_parses_valid_dict():
    ticket = AfterSalesTicket.model_validate(
        {
            "order_id": "A123",
            "request_type": "return_refund",
            "expected_solution": "Refund after return.",
            "reason": "Damaged",
            "missing_fields": [],
        }
    )
    assert ticket.request_type is RequestType.return_refund
    assert ticket.order_id == "A123"


def test_invalid_request_type_rejected():
    with pytest.raises(ValidationError):
        AfterSalesTicket.model_validate(
            {"order_id": None, "request_type": "teleport", "expected_solution": "x"}
        )


def test_missing_fields_defaults_empty():
    ticket = AfterSalesTicket(
        order_id=None, request_type=RequestType.other, expected_solution="x", reason=None
    )
    assert ticket.missing_fields == []


def test_extract_request_rejects_blank():
    with pytest.raises(ValidationError):
        ExtractRequest(text="   ")


def test_extract_request_strips_and_limits():
    assert ExtractRequest(text="  hi ").text == "hi"
    with pytest.raises(ValidationError):
        ExtractRequest(text="a" * 4001)
