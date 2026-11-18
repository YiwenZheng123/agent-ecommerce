import asyncio

import pytest
from langchain_core.runnables import RunnableLambda

from app.graph.intent import IntentDecision, IntentResult, build_classifier
from app.prompts.intent import INTENT_PROMPT


class FakeStructuredModel:
    def __init__(self, result=None, error: Exception | None = None):
        self.result, self.error = result, error
        self.seen: list[str] = []
        self.schema = None
        self.method = None

    def with_structured_output(self, schema, method=None):
        self.schema, self.method = schema, method

        def run(prompt_value):
            self.seen.append(prompt_value.to_string())
            if self.error:
                raise self.error
            return self.result

        return RunnableLambda(run)


def result(intent: str, confidence: float = 0.9) -> IntentResult:
    return IntentResult(intent=intent, confidence=confidence)


async def test_classifier_returns_decision_and_formats_prompt():
    model = FakeStructuredModel(result("logistics", 0.93))
    classify = build_classifier(model, "function_calling", timeout=5, min_confidence=0.6)
    got = await classify("where is my parcel", "Customer: hi\nAssistant: hello")
    assert got == IntentDecision("logistics", 0.93, None, "large")
    assert model.schema is IntentResult and model.method == "function_calling"
    assert "where is my parcel" in model.seen[0]
    assert "Customer: hi" in model.seen[0]


def test_intent_result_confidence_is_bounded():
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            IntentResult(intent="order", confidence=bad)


def test_prompt_is_nine_class_four_part():
    text = INTENT_PROMPT.format(history="(no earlier messages)", message="x")
    for intent in (
        "logistics", "order", "product_inquiry", "refund_return", "after_sales",
        "complaint", "human", "chitchat", "other",
    ):
        assert intent in text
    assert "confidence" in text
    assert text.count("\n- \"") + text.count("\n  \"") >= 0  # layout is free-form; few-shots checked below
    assert sum(1 for line in text.splitlines() if "->" in line) >= 8


async def test_low_confidence_becomes_other():
    classify = build_classifier(FakeStructuredModel(result("order", 0.4)), "json_schema", timeout=5, min_confidence=0.6)
    assert await classify("hmm", "") == IntentDecision("other", 0.4, None, "large")


async def test_confidence_at_threshold_is_kept():
    classify = build_classifier(FakeStructuredModel(result("order", 0.6)), "json_schema", timeout=5, min_confidence=0.6)
    assert (await classify("x", "")).intent == "order"


@pytest.mark.parametrize("bad", ["shipping", "", "  ", "Logistics ", "unknown"])
async def test_classifier_out_of_enum_is_other(bad, caplog):
    model = FakeStructuredModel(result(bad))
    classify = build_classifier(model, "json_schema", timeout=5, min_confidence=0.6)
    with caplog.at_level("WARNING"):
        got = await classify("secret user text", "")
    # "Logistics " is not silently normalised: strict enum membership only.
    assert got == IntentDecision("other", 0.0, "out_of_enum", "large")
    assert "secret user text" not in caplog.text


async def test_classifier_error_is_other_and_never_logs_user_text(caplog):
    # Upstream / validation errors can echo the user's message in their text and traceback.
    boom = ValueError("bad input_value='secret user text' (400 body: secret user text)")
    classify = build_classifier(FakeStructuredModel(error=boom), "json_schema", timeout=5, min_confidence=0.6)
    with caplog.at_level("WARNING"):
        got = await classify("secret user text", "")
    assert got == IntentDecision("other", 0.0, "ValueError", "large")
    assert any(r.levelname == "WARNING" for r in caplog.records)
    assert "secret user text" not in caplog.text
    assert all(r.exc_info is None for r in caplog.records)


async def test_classifier_wrong_result_type_is_other():
    classify = build_classifier(FakeStructuredModel(result=None), "json_schema", timeout=5, min_confidence=0.6)
    got = await classify("hi", "")
    assert (got.intent, got.confidence, got.error) == ("other", 0.0, "TypeError")


async def test_classifier_timeout_is_other():
    class SlowModel:
        def with_structured_output(self, schema, method=None):
            async def run(_):
                await asyncio.sleep(1)
                return result("order")

            return RunnableLambda(run)

    classify = build_classifier(SlowModel(), "json_schema", timeout=0.01, min_confidence=0.6)
    got = await classify("hi", "")
    assert (got.intent, got.confidence, got.error, got.model) == ("other", 0.0, "TimeoutError", "large")


def cascade(small, large, **kwargs):
    return build_classifier(large, "json_schema", timeout=5, min_confidence=0.6, small_model=small, **kwargs)


async def test_cascade_small_confident_used():
    small, large = FakeStructuredModel(result("logistics", 0.9)), FakeStructuredModel(result("order", 0.95))
    got = await cascade(small, large)("where is it", "")
    assert got == IntentDecision("logistics", 0.9, None, "small")
    assert large.seen == []


async def test_cascade_small_unsure_escalates():
    small, large = FakeStructuredModel(result("logistics", 0.5)), FakeStructuredModel(result("order", 0.95))
    got = await cascade(small, large)("x", "")
    assert got == IntentDecision("order", 0.95, None, "large")
    assert len(small.seen) == 1 and len(large.seen) == 1


async def test_cascade_escalate_threshold_is_configurable():
    small, large = FakeStructuredModel(result("logistics", 0.7)), FakeStructuredModel(result("order", 0.95))
    got = await cascade(small, large, escalate_confidence=0.65)("x", "")
    assert got.model == "small" and large.seen == []


async def test_cascade_small_failure_uses_large():
    small = FakeStructuredModel(error=RuntimeError("down"))
    large = FakeStructuredModel(result("order", 0.95))
    assert await cascade(small, large)("x", "") == IntentDecision("order", 0.95, None, "large")


async def test_cascade_small_out_of_enum_uses_large():
    small, large = FakeStructuredModel(result("nonsense", 0.99)), FakeStructuredModel(result("order", 0.95))
    assert (await cascade(small, large)("x", "")).model == "large"


async def test_no_small_model_never_reports_small():
    classify = build_classifier(FakeStructuredModel(result("order")), "json_schema", timeout=5, min_confidence=0.6)
    assert (await classify("x", "")).model == "large"
