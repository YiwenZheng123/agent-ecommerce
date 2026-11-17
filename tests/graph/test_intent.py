import asyncio

import pytest
from langchain_core.runnables import RunnableLambda

from app.graph.intent import IntentResult, build_classifier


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


async def test_classifier_returns_valid_intent():
    model = FakeStructuredModel(IntentResult(intent="logistics"))
    classify = build_classifier(model, "function_calling", timeout=5)
    assert await classify("where is my parcel", "") == "logistics"
    assert model.schema is IntentResult and model.method == "function_calling"
    assert "where is my parcel" in model.seen[0]


@pytest.mark.parametrize("bad", ["shipping", "", "  ", "Logistics "])
async def test_classifier_out_of_enum_is_unknown(bad, caplog):
    classify = build_classifier(FakeStructuredModel(IntentResult(intent=bad)), "json_schema", timeout=5)
    with caplog.at_level("WARNING"):
        got = await classify("secret user text", "")
    # "Logistics " is not silently normalised: strict enum membership only.
    assert got == "unknown"
    assert "secret user text" not in caplog.text


async def test_classifier_error_is_unknown_and_never_logs_user_text(caplog):
    # Upstream / validation errors can echo the user's message in their text and traceback.
    boom = ValueError("bad input_value='secret user text' (400 body: secret user text)")
    classify = build_classifier(FakeStructuredModel(error=boom), "json_schema", timeout=5)
    with caplog.at_level("WARNING"):
        assert await classify("secret user text", "") == "unknown"
    assert any(r.levelname == "WARNING" for r in caplog.records)
    assert "secret user text" not in caplog.text
    assert all(r.exc_info is None for r in caplog.records)


async def test_classifier_wrong_result_type_is_unknown():
    classify = build_classifier(FakeStructuredModel(result=None), "json_schema", timeout=5)
    assert await classify("hi", "") == "unknown"


async def test_classifier_timeout_is_unknown():
    class SlowModel:
        def with_structured_output(self, schema, method=None):
            async def run(_):
                await asyncio.sleep(1)
                return IntentResult(intent="order")

            return RunnableLambda(run)

    classify = build_classifier(SlowModel(), "json_schema", timeout=0.01)
    assert await classify("hi", "") == "unknown"


async def test_classifier_passes_prev_ai_message():
    model = FakeStructuredModel(IntentResult(intent="order"))
    classify = build_classifier(model, "json_schema", timeout=5)
    await classify("1001", "Could you give me your order number?")
    assert "Could you give me your order number?" in model.seen[0]
    assert "1001" in model.seen[0]
