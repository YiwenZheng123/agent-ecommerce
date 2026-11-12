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
