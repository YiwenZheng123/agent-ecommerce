"""Tool registry: argument validation, timeout, retry and error handling."""

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.knowledge.reranker import RerankerUnavailableError
from app.knowledge.vector_store import KnowledgeEmptyError, KnowledgeSchemaError, KnowledgeUnavailableError

logger = logging.getLogger(__name__)

_UNKNOWN_TOOL = "Unknown tool"
_TIMEOUT = "The lookup timed out. Please try again later."
TIMEOUT_MESSAGE = _TIMEOUT
_UNAVAILABLE = "The lookup service is temporarily unavailable."
UNAVAILABLE_MESSAGE = _UNAVAILABLE
_INTERNAL = "The lookup failed due to an internal error."


@dataclass(frozen=True)
class ToolContext:
    conversation_id: int
    session_factory: async_sessionmaker[AsyncSession]
    max_results: int
    user_id: str  # trusted, from the request; never a model-filled argument
    knowledge: Any = None  # RetrievalPipeline, injected server-side (used by query_faq)


@dataclass
class ToolResult:
    call_id: str
    name: str
    ok: bool
    content: str

    def to_message(self) -> ToolMessage:
        return ToolMessage(content=self.content, tool_call_id=self.call_id, name=self.name)


def _error_content(message: str) -> str:
    return json.dumps({"ok": False, "error": message})


class ToolRegistry:
    def __init__(self, timeout_seconds: float, max_retries: int, backoff_seconds: float = 0.2):
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._backoff = backoff_seconds
        self._tools: dict[str, BaseTool] = {}
        self._timeouts: dict[str, float] = {}
        self._no_timeout_retry: set[str] = set()

    def register(self, tool: BaseTool, *, timeout: float | None = None, retry_on_timeout: bool = True) -> None:
        """`timeout` overrides the registry-wide limit for this tool (None keeps the global one).

        `retry_on_timeout=False`: a timed-out call is not retried (transient backend errors still are).
        """
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool
        if timeout is not None:
            self._timeouts[tool.name] = timeout
        if not retry_on_timeout:
            self._no_timeout_retry.add(tool.name)

    def timeout_for(self, name: str) -> float:
        return self._timeouts.get(name, self._timeout)

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> BaseTool:
        """The registered tool by name (read-only lookup); KeyError if it is not registered."""
        return self._tools[name]

    def bind_schemas(self) -> list[BaseTool]:
        return list(self._tools.values())

    async def execute(self, call: ToolCall, context: ToolContext) -> ToolResult:
        name = call["name"]
        call_id = call["id"] or ""

        def result(ok: bool, content: str) -> ToolResult:
            return ToolResult(call_id=call_id, name=name, ok=ok, content=content)

        tool = self._tools.get(name)
        if tool is None:
            return result(False, _error_content(_UNKNOWN_TOOL))

        last_error = _INTERNAL
        for attempt in range(self._max_retries + 1):
            try:
                payload = await asyncio.wait_for(
                    tool.ainvoke({**call["args"], "context": context}),
                    timeout=self.timeout_for(name),
                )
                if not isinstance(payload, dict) or not isinstance(payload.get("ok"), bool):
                    raise TypeError("Tool returned an invalid payload")
                return result(payload["ok"], json.dumps(payload))
            except ValidationError as exc:
                msg = "; ".join(str(err["msg"]) for err in exc.errors())
                return result(False, _error_content(f"Invalid arguments: {msg}"))
            except (RerankerUnavailableError, KnowledgeSchemaError, KnowledgeEmptyError):
                # Not transient (model missing, schema mismatch, nothing vectorized): retrying cannot help.
                return result(False, _error_content(_UNAVAILABLE))
            except (TimeoutError, OperationalError, InterfaceError, KnowledgeUnavailableError) as exc:
                last_error = _TIMEOUT if isinstance(exc, TimeoutError) else _UNAVAILABLE
                if isinstance(exc, TimeoutError) and name in self._no_timeout_retry:
                    break
                if attempt < self._max_retries:
                    await asyncio.sleep(self._backoff * 2**attempt)
            except Exception as exc:
                # Log only the tool name and exception class: messages may hold phone numbers.
                logger.error("Tool %s failed with %s", name, type(exc).__name__)
                return result(False, _error_content(_INTERNAL))
        return result(False, _error_content(last_error))
