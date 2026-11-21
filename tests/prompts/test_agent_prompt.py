from langchain_core.messages import HumanMessage

from app.graph.orders import order_summary
from app.prompts.agent import (
    MATERIALS_HEADER,
    MATERIALS_SECTIONS,
    build_agent_prompt,
    evidence_text,
    materials_message,
    refund_text,
)
from app.tools.mock_data import get_order

ORDER_1003 = order_summary(get_order("1003"))
CITATION = {"n": 1, "question": "What is the return window?", "answer": "30 days from delivery."}


def test_section_titles_and_order():
    assert MATERIALS_SECTIONS == (
        "Earlier conversation summary",
        "Standardized question",
        "Refund decision",
        "Knowledge evidence",
    )


def test_materials_message_all_sections_in_fixed_order():
    msg = materials_message(summary="S-TEXT", resolved="R-TEXT", refund="F-TEXT", evidence="E-TEXT")
    assert isinstance(msg, HumanMessage)
    assert msg.content.startswith(MATERIALS_HEADER)
    content = msg.content
    order = [content.index(f"{title}\n{body}") for title, body in zip(
        MATERIALS_SECTIONS, ["S-TEXT", "R-TEXT", "F-TEXT", "E-TEXT"], strict=True
    )]
    assert order == sorted(order)


def test_materials_message_skips_missing_sections():
    content = materials_message(summary=None, resolved=None, refund=None, evidence="E-TEXT").content
    assert "Knowledge evidence\nE-TEXT" in content
    for title in MATERIALS_SECTIONS[:3]:
        assert title not in content


def test_materials_message_none_when_empty():
    assert materials_message(summary=None, resolved=None, refund=None, evidence=None) is None
    assert materials_message(summary="", resolved="", refund="", evidence="") is None


def test_evidence_text_keeps_given_order():
    second = {**CITATION, "n": 2, "question": "Q2?", "answer": "A2."}
    content = evidence_text("Return window", [second, CITATION])
    assert "Standard question: Return window" in content
    assert content.index("[2] Q: Q2? A: A2.") < content.index("[1] Q: What is the return window?")


def test_refund_text_with_order_has_summary_no_phone():
    content = refund_text(ORDER_1003, picked=False)
    assert "record_refund_verdict" in content
    assert "1003" in content and ORDER_1003["items"][0]["name"] in content
    assert "1380000" not in content
    assert "not_applicable" in content


def test_refund_text_forbids_asking_reason_and_defines_eligibility():
    content = refund_text(ORDER_1003, picked=False)
    assert "Do not ask for the refund reason" in content
    assert "is an eligibility question" in content
    assert "Use not_applicable only when" in content
    assert "Do not ask for the refund reason" in refund_text(ORDER_1003, picked=True)


def test_refund_text_without_order_forbids_verdict():
    content = refund_text(None, picked=False)
    assert "Do not call record_refund_verdict" in content
    assert "Order ID" not in content


def test_refund_text_after_picker_says_customer_selected_order():
    assert "selected this order from their order list" in refund_text(ORDER_1003, picked=True)
    assert "selected this order" not in refund_text(ORDER_1003, picked=False)
    assert "selected this order" not in refund_text(None, picked=True)


def test_evidence_references_point_at_materials_message():
    system = build_agent_prompt("Acme Store", "Ava").content
    refund = refund_text(ORDER_1003, picked=False) + refund_text(None, picked=False)
    for text in (system, refund):
        assert "Knowledge evidence system message" not in text
        assert '"Knowledge evidence" system message' not in text
        assert "Knowledge evidence message" not in text
    phrase = "the Knowledge evidence section of the materials message after the customer's question"
    assert phrase in system and phrase in refund


def test_system_prompt_explains_the_summary_section():
    from app.prompts.agent import build_agent_prompt

    text = build_agent_prompt("Shop", "Ava").content
    assert "Earlier conversation summary" in text
    assert "oldest part of this conversation" in text and "oldest first" in text


def test_system_prompt_explains_the_gap_marker():
    from app.prompts.agent import build_agent_prompt
    from app.repositories.summaries import SUMMARY_GAP_MARKER

    text = build_agent_prompt("Shop", "Ava").content
    assert SUMMARY_GAP_MARKER in text
    assert "very start of the conversation" in text
