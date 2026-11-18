import asyncio

import pytest
from langchain_core.runnables import RunnableLambda

from app.knowledge.query import ExpandResult, build_expander
from tests.knowledge.test_query import FakeStructuredModel

STANDARD = "Can I return my K8 vacuum after opening it?"


async def test_expander_returns_count_queries():
    model = FakeStructuredModel(
        ExpandResult(
            queries=["  ", STANDARD, "How long do I have to return it?", " Who pays return shipping? ", "a", "b"]
        )
    )
    expand = build_expander(model, "function_calling", timeout=5, count=3)
    assert await expand(STANDARD, ["K8 vacuum"]) == [
        "How long do I have to return it?",
        "Who pays return shipping?",
        "a",
    ]
    assert model.schema is ExpandResult and model.method == "function_calling"
    assert STANDARD in model.seen[0] and "K8 vacuum" in model.seen[0]


@pytest.mark.parametrize(
    "model",
    [
        FakeStructuredModel(error=RuntimeError("boom")),
        FakeStructuredModel(ExpandResult(queries=[])),
        FakeStructuredModel(ExpandResult(queries=[" ", STANDARD])),
        FakeStructuredModel(result=None),
    ],
)
async def test_expander_failure_returns_empty(model, caplog):
    expand = build_expander(model, "json_schema", timeout=5, count=3)
    with caplog.at_level("WARNING", logger="app.knowledge.query"):
        assert await expand(STANDARD, []) == []
    assert "query expansion" in caplog.text
    assert not any("K8" in r.getMessage() for r in caplog.records)


async def test_expander_timeout_returns_empty():
    class SlowModel:
        def with_structured_output(self, schema, method=None):
            async def run(_):
                await asyncio.sleep(1)
                return ExpandResult(queries=["late"])

            return RunnableLambda(run)

    expand = build_expander(SlowModel(), "json_schema", timeout=0.05, count=3)
    assert await expand(STANDARD, []) == []


async def test_expander_failure_logs_type_name_only(caplog):
    class BoomModel:
        def with_structured_output(self, schema, method=None):
            async def run(_):
                raise ValueError(f"model echoed: {STANDARD}")

            return RunnableLambda(run)

    expand = build_expander(BoomModel(), "json_schema", timeout=5, count=3)
    assert await expand(STANDARD, []) == []
    assert "expand_error=ValueError" in caplog.text
    assert "K8 vacuum" not in caplog.text and all(r.exc_info is None for r in caplog.records)
