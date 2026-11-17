import asyncio
import json
import logging
from typing import Annotated, Any

import pytest
from pydantic import BaseModel, model_validator
from langchain_core.tools import InjectedToolArg, tool
from sqlalchemy.exc import OperationalError

from app.tools.registry import ToolContext, ToolRegistry


class EchoArgs(BaseModel):
    x: str
    context: Annotated[Any, InjectedToolArg]

    @model_validator(mode="after")
    def _not_bad(self):
        if self.x == "bad":
            raise ValueError("x must not be 'bad'")
        return self


def make_ctx() -> ToolContext:
    return ToolContext(conversation_id=1, session_factory=None, max_results=10, user_id="u1")  # type: ignore[arg-type]


def make_registry(max_retries: int = 2) -> tuple[ToolRegistry, dict]:
    state = {"calls": 0, "ctx": None, "flaky_failures": 1}

    @tool(args_schema=EchoArgs)
    async def echo(x: str, context: Any = None) -> dict:
        """Echo."""
        state["calls"] += 1
        state["ctx"] = context
        return {"ok": True, "echo": x}

    @tool(args_schema=EchoArgs)
    async def slow(x: str, context: Any = None) -> dict:
        """Slow."""
        state["calls"] += 1
        await asyncio.sleep(1)
        return {"ok": True}

    @tool(args_schema=EchoArgs)
    async def flaky(x: str, context: Any = None) -> dict:
        """Flaky."""
        state["calls"] += 1
        if state["calls"] <= state["flaky_failures"]:
            raise OperationalError("x", {}, Exception())
        return {"ok": True, "echo": x}

    @tool(args_schema=EchoArgs)
    async def boom(x: str, context: Any = None) -> dict:
        """Boom."""
        raise RuntimeError("secret 13800001001")

    reg = ToolRegistry(timeout_seconds=0.05, max_retries=max_retries, backoff_seconds=0)
    for t in (echo, slow, flaky, boom):
        reg.register(t)
    return reg, state


def call(name: str, x: str = "hi") -> dict:
    return {"name": name, "args": {"x": x}, "id": "call_1", "type": "tool_call"}


async def test_execute_success():
    reg, _ = make_registry()
    c = call("echo")
    result = await reg.execute(c, make_ctx())
    assert result.ok is True
    assert json.loads(result.content)["echo"] == "hi"
    assert result.to_message().tool_call_id == c["id"]


async def test_injected_context_hidden_and_passed():
    reg, state = make_registry()
    schema = reg.bind_schemas()[0].tool_call_schema.model_json_schema()
    assert "context" not in schema["properties"]
    ctx = make_ctx()
    await reg.execute(call("echo"), ctx)
    assert state["ctx"] is ctx


async def test_unknown_tool():
    reg, _ = make_registry()
    result = await reg.execute(call("nope"), make_ctx())
    assert result.ok is False
    assert json.loads(result.content) == {"ok": False, "error": "Unknown tool"}


async def test_validation_error_not_retried():
    reg, state = make_registry()
    result = await reg.execute(call("echo", "bad"), make_ctx())
    assert result.ok is False
    assert json.loads(result.content)["error"].startswith("Invalid arguments:")
    assert state["calls"] == 0  # validation fails before the tool body runs


async def test_timeout_retried_then_fails():
    reg, state = make_registry(max_retries=2)
    result = await reg.execute(call("slow"), make_ctx())
    assert result.ok is False
    assert json.loads(result.content)["error"] == "The lookup timed out. Please try again later."
    assert state["calls"] == 3


async def test_transient_db_error_recovers():
    reg, state = make_registry()
    result = await reg.execute(call("flaky"), make_ctx())
    assert result.ok is True
    assert state["calls"] == 2


async def test_transient_db_error_exhausted():
    reg, state = make_registry(max_retries=1)
    state["flaky_failures"] = 99
    result = await reg.execute(call("flaky"), make_ctx())
    assert json.loads(result.content)["error"] == "The lookup service is temporarily unavailable."
    assert state["calls"] == 2


async def test_knowledge_unavailable_is_retried_then_unavailable():
    from app.knowledge.vector_store import KnowledgeUnavailableError

    calls = {"n": 0}

    @tool(args_schema=EchoArgs)
    async def kb_down(x: str, context: Any = None) -> dict:
        """KB down."""
        calls["n"] += 1
        raise KnowledgeUnavailableError("milvus is down")

    reg = ToolRegistry(timeout_seconds=1, max_retries=1, backoff_seconds=0)
    reg.register(kb_down)
    result = await reg.execute(call("kb_down"), make_ctx())
    assert result.ok is False
    assert json.loads(result.content)["error"] == "The lookup service is temporarily unavailable."
    assert calls["n"] == 2


async def test_reranker_failure_is_not_retried():
    from app.knowledge.reranker import RerankerUnavailableError

    calls = {"n": 0}

    @tool(args_schema=EchoArgs)
    async def rr_down(x: str, context: Any = None) -> dict:
        """Reranker down."""
        calls["n"] += 1
        raise RerankerUnavailableError("model missing")

    reg = ToolRegistry(timeout_seconds=1, max_retries=2, backoff_seconds=0)
    reg.register(rr_down)
    result = await reg.execute(call("rr_down"), make_ctx())
    assert result.ok is False
    assert json.loads(result.content)["error"] == "The lookup service is temporarily unavailable."
    assert calls["n"] == 1


async def test_schema_mismatch_is_not_retried():
    from app.knowledge.vector_store import KnowledgeSchemaError

    calls = {"n": 0}

    @tool(args_schema=EchoArgs)
    async def schema_old(x: str, context: Any = None) -> dict:
        """Outdated schema."""
        calls["n"] += 1
        raise KnowledgeSchemaError("run make kb-rebuild")

    reg = ToolRegistry(timeout_seconds=1, max_retries=2, backoff_seconds=0)
    reg.register(schema_old)
    result = await reg.execute(call("schema_old"), make_ctx())
    assert result.ok is False
    assert json.loads(result.content)["error"] == "The lookup service is temporarily unavailable."
    assert calls["n"] == 1


async def test_registry_per_tool_timeout():
    reg, _ = make_registry(max_retries=0)  # global timeout 0.05s

    @tool(args_schema=EchoArgs)
    async def slow_allowed(x: str, context: Any = None) -> dict:
        """Slow, own limit."""
        await asyncio.sleep(0.2)
        return {"ok": True}

    @tool(args_schema=EchoArgs)
    async def slow_global(x: str, context: Any = None) -> dict:
        """Slow, global limit."""
        await asyncio.sleep(0.2)
        return {"ok": True}

    reg.register(slow_allowed, timeout=2)
    reg.register(slow_global)
    assert (await reg.execute(call("slow_allowed"), make_ctx())).ok is True
    timed_out = await reg.execute(call("slow_global"), make_ctx())
    assert json.loads(timed_out.content)["error"] == "The lookup timed out. Please try again later."


async def test_timeout_not_retried_when_tool_opts_out():
    from app.knowledge.vector_store import KnowledgeUnavailableError

    calls = {"slow": 0, "down": 0}

    @tool(args_schema=EchoArgs)
    async def slow_once(x: str, context: Any = None) -> dict:
        """Slow, no retry on timeout."""
        calls["slow"] += 1
        await asyncio.sleep(1)
        return {"ok": True}

    @tool(args_schema=EchoArgs)
    async def down_once(x: str, context: Any = None) -> dict:
        """Transient backend error, still retried."""
        calls["down"] += 1
        raise KnowledgeUnavailableError("milvus is down")

    reg = ToolRegistry(timeout_seconds=0.05, max_retries=2, backoff_seconds=0)
    reg.register(slow_once, retry_on_timeout=False)
    reg.register(down_once, retry_on_timeout=False)
    timed_out = await reg.execute(call("slow_once"), make_ctx())
    assert json.loads(timed_out.content)["error"] == "The lookup timed out. Please try again later."
    assert calls["slow"] == 1
    down = await reg.execute(call("down_once"), make_ctx())
    assert json.loads(down.content)["error"] == "The lookup service is temporarily unavailable."
    assert calls["down"] == 3


def test_tool_context_knowledge_defaults_to_none():
    assert make_ctx().knowledge is None


async def test_unexpected_error_is_generic_and_not_logged_verbatim(caplog):
    reg, _ = make_registry()
    with caplog.at_level(logging.ERROR):
        result = await reg.execute(call("boom"), make_ctx())
    assert json.loads(result.content)["error"] == "The lookup failed due to an internal error."
    assert "RuntimeError" in caplog.text
    assert "13800001001" not in caplog.text


def test_duplicate_register_raises():
    reg, _ = make_registry()
    with pytest.raises(ValueError):
        reg.register(reg.bind_schemas()[0])


def test_get_returns_registered_tool():
    reg, _ = make_registry()
    assert reg.get("echo").name == "echo"
    with pytest.raises(KeyError):
        reg.get("missing")
