import asyncio
import json

from app.core.config import Settings
from app.tools import TOOL_NAMES, build_registry
from app.tools.registry import ToolContext


def test_build_registry_names():
    registry = build_registry(Settings(llm_api_key="k", _env_file=None))
    assert registry.names == list(TOOL_NAMES)


def test_bound_schemas_hide_context():
    registry = build_registry(Settings(llm_api_key="k", _env_file=None))
    tools = registry.bind_schemas()
    assert len(tools) == 5
    for tool in tools:
        assert "context" not in tool.tool_call_schema.model_json_schema()["properties"]


def test_query_faq_has_its_own_timeout():
    settings = Settings(llm_api_key="k", kb_tool_timeout_seconds=17, _env_file=None)
    registry = build_registry(settings)
    assert registry.timeout_for("query_faq") == 17
    assert registry.timeout_for("query_order") == settings.tool_timeout_seconds


async def test_timed_out_query_faq_is_not_retried():
    class SlowPipeline:
        min_rerank_score = 0.05
        calls = 0

        async def run(self, question, *, product_category=None, **kw):
            SlowPipeline.calls += 1
            await asyncio.sleep(1)

    settings = Settings(llm_api_key="k", kb_tool_timeout_seconds=0.05, tool_max_retries=2, _env_file=None)
    registry = build_registry(settings)
    ctx = ToolContext(1, None, 10, "u1", SlowPipeline())  # type: ignore[arg-type]
    result = await registry.execute(
        {"name": "query_faq", "args": {"question": "Returns?"}, "id": "c1", "type": "tool_call"}, ctx
    )
    assert json.loads(result.content)["error"] == "The lookup timed out. Please try again later."
    assert SlowPipeline.calls == 1


def test_query_faq_schema_exposes_question_and_category_only():
    registry = build_registry(Settings(llm_api_key="k", _env_file=None))
    tool = next(t for t in registry.bind_schemas() if t.name == "query_faq")
    props = tool.tool_call_schema.model_json_schema()["properties"]
    assert set(props) == {"question", "product_category"}
