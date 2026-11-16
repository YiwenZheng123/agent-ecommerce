from app.core.config import Settings
from app.tools import TOOL_NAMES, build_registry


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


def test_query_faq_schema_exposes_question_and_category_only():
    registry = build_registry(Settings(llm_api_key="k", _env_file=None))
    tool = next(t for t in registry.bind_schemas() if t.name == "query_faq")
    props = tool.tool_call_schema.model_json_schema()["properties"]
    assert set(props) == {"question", "product_category"}
