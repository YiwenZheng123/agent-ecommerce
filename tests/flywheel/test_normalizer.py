import asyncio

import pytest
from langchain_core.runnables import RunnableLambda

from app.flywheel.candidates import Candidate
from app.flywheel.normalizer import NormalizeError, NormalizeResult, build_normalizer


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


CANDS = [Candidate(7, "What is the delivery fee?", "pending")]


async def test_normalizer_returns_result_and_renders_candidates():
    model = FakeStructuredModel(NormalizeResult(normalized_question="What is the delivery fee?", suggested_answer="x", matched_question_id=7))
    normalize = build_normalizer(model, "function_calling", timeout=5)
    out = await normalize("how much 4 postage??", CANDS)
    assert out.matched_question_id == 7
    assert model.schema is NormalizeResult and model.method == "function_calling"
    assert "how much 4 postage??" in model.seen[0] and "[7]" in model.seen[0]


async def test_normalizer_drops_unknown_match():
    model = FakeStructuredModel(NormalizeResult(normalized_question="q", suggested_answer="a", matched_question_id=99))
    out = await build_normalizer(model, "json_schema", timeout=5)("raw", CANDS)
    assert out.matched_question_id is None
    assert out.normalized_question == "q"


async def test_normalizer_timeout_raises():
    class SlowModel:
        def with_structured_output(self, schema, method=None):
            async def run(_):
                await asyncio.sleep(1)

            return RunnableLambda(run)

    with pytest.raises(NormalizeError):
        await build_normalizer(SlowModel(), "json_schema", timeout=0.05)("raw", CANDS)


async def test_normalizer_exception_raises():
    model = FakeStructuredModel(error=RuntimeError("boom"))
    with pytest.raises(NormalizeError):
        await build_normalizer(model, "json_schema", timeout=5)("raw", CANDS)


async def test_normalizer_wrong_type_raises():
    with pytest.raises(NormalizeError):
        await build_normalizer(FakeStructuredModel(result=None), "json_schema", timeout=5)("raw", CANDS)
