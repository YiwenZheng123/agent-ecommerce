import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.prompts import ChatPromptTemplate
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.knowledge.citations import Citation
from app.knowledge.pipeline import RetrievalPipeline
from app.knowledge.self_check import SelfChecker
from app.memory.trimming import TokenCounter, trim_history
from app.repositories.messages import MessageRepository
from app.services.faq_turn import assess, build_follow_up, neutralize_history, renumber
from app.tools.registry import ToolContext, ToolRegistry, ToolResult

_INVALID_ARGS = json.dumps({"ok": False, "error": "Invalid tool arguments (not valid JSON)."})
INVALID_ARGS = _INVALID_ARGS  # public alias, reused by the ch05 agent
_TOO_MANY_CALLS = json.dumps({"ok": False, "error": "Too many tool calls in one turn"})


# Some upstreams (DeepSeek) emit tool calls as raw text markup when they cannot make a real one.
_TOOL_MARKUP_MARKERS = ("DSML", "<｜")


def has_tool_markup(text: str) -> bool:
    """True if the text contains an upstream's raw tool-call markup instead of a real answer."""
    return any(marker in text for marker in _TOOL_MARKUP_MARKERS)


class EmptyReplyError(Exception):
    """The upstream stream finished without producing any text (or only tool-call markup)."""


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolStatus:
    call_id: str
    name: str
    status: Literal["running", "done"]
    ok: bool | None


@dataclass(frozen=True)
class Citations:
    """Every citable FAQ evidence item of the turn; sent after the answer, before the stream ends."""

    items: list[Citation]


ChatEvent = TextDelta | ToolStatus | Citations


class ChatService:
    def __init__(
        self,
        model: BaseChatModel,
        registry: ToolRegistry,
        prompt: ChatPromptTemplate,
        messages: MessageRepository,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        history_token_budget: int,
        max_results: int,
        max_calls_per_turn: int,
        token_counter: TokenCounter = count_tokens_approximately,
        knowledge: RetrievalPipeline | None = None,
        self_checker: SelfChecker | None = None,
    ) -> None:
        self._model = model
        self._registry = registry
        self._prompt = prompt
        self._messages = messages
        self._session_factory = session_factory
        self._budget = history_token_budget
        self._max_results = max_results
        self._max_calls = max_calls_per_turn
        self._token_counter = token_counter
        self._knowledge = knowledge
        self._self_checker = self_checker  # None: no self-check

    async def stream_turn(
        self, conversation_id: int, message: str, *, user_id: str
    ) -> AsyncIterator[ChatEvent]:
        """Run one chat turn: at most one round of tool calls, then a final answer.

        Text and tool progress are streamed as events. The whole turn is persisted in one
        transaction only after the final answer finishes; errors propagate unchanged and
        closing/cancelling the generator early leaves the stored history untouched.
        `user_id` is the verified owner of the conversation; tools receive it through the
        injected context to scope order lookups to that customer.
        """
        history = trim_history(
            await self._messages.load_history(conversation_id), self._budget, self._token_counter
        )
        # Earlier turns' [n] must not collide with this turn's numbering (the stored history keeps them).
        history = neutralize_history(history)
        base = self._prompt.format_messages(history=history, input=message)

        first: AIMessageChunk | None = None
        raw_calls: dict[int, dict[str, Any]] = {}
        tools_model = self._model.bind_tools(self._registry.bind_schemas())
        streamed = ""
        async for chunk in tools_model.astream(base):
            if chunk.text:
                # Until a tool call shows up this may be a plain answer: guard it like the final one.
                if not raw_calls and has_tool_markup(streamed + chunk.text):
                    raise EmptyReplyError("Upstream returned tool-call markup instead of an answer")
                streamed += chunk.text
                yield TextDelta(chunk.text)
            first = chunk if first is None else first + chunk
            # LangChain parses truncated JSON leniently, so keep the raw args to validate strictly.
            for part in chunk.tool_call_chunks:
                entry = raw_calls.setdefault(part["index"] or 0, {"id": None, "name": None, "args": ""})
                entry["id"] = entry["id"] or part["id"]
                entry["name"] = entry["name"] or part["name"]
                entry["args"] += part["args"] or ""

        calls: list[dict[str, Any]] = []
        preamble = ""
        if first is not None:
            preamble = first.text
        for _, raw in sorted(raw_calls.items()):
            try:
                args = json.loads(raw["args"], strict=False) if raw["args"].strip() else {}
            except json.JSONDecodeError:
                args = None
            invalid = not isinstance(args, dict)
            calls.append(
                {"id": raw["id"], "name": raw["name"], "args": {} if invalid else args, "invalid": invalid}
            )
        for i, call in enumerate(calls):
            call["id"] = call["id"] or f"call_{i}"
            call["name"] = call["name"] or ""

        if not calls:
            if not preamble:
                raise EmptyReplyError("Upstream returned a reply with no text")
            await self._messages.append_turn(
                conversation_id, [HumanMessage(message), AIMessage(preamble)]
            )
            return

        ai_call_msg = AIMessage(
            content=preamble,
            tool_calls=[
                {"id": c["id"], "name": c["name"], "args": c["args"], "type": "tool_call"}
                for c in calls
            ],
        )
        results: list[ToolResult] = []
        for i, call in enumerate(calls):
            yield ToolStatus(call["id"], call["name"], "running", None)
            if call["invalid"]:
                result = ToolResult(call["id"], call["name"], False, _INVALID_ARGS)
            elif i >= self._max_calls:
                result = ToolResult(call["id"], call["name"], False, _TOO_MANY_CALLS)
            else:
                result = await self._registry.execute(
                    {"id": call["id"], "name": call["name"], "args": call["args"], "type": "tool_call"},
                    ToolContext(
                        conversation_id, self._session_factory, self._max_results, user_id, self._knowledge
                    ),
                )
            results.append(result)
            yield ToolStatus(call["id"], call["name"], "done", result.ok)

        # One evidence numbering per turn; the persisted ToolMessages carry it too.
        results, faq_calls, citations = renumber(results)
        tool_messages: list[ToolMessage] = [r.to_message() for r in results]
        # No FAQ calls: no self-check. The citations event maps every number the model sees.
        outcome = await assess(message, faq_calls, self._self_checker, citations)

        final_parts: list[str] = []
        # The refusal instruction (if any) is only for this answer: it is never persisted.
        follow_up: list[BaseMessage] = build_follow_up(base, ai_call_msg, tool_messages, outcome)
        # Tools stay bound (history contains tool calls) but are forbidden: one round only.
        # Any tool_calls in this response are ignored; only its text is the answer.
        final_model = self._model.bind_tools(self._registry.bind_schemas(), tool_choice="none")
        async for chunk in final_model.astream(follow_up):
            if chunk.text:
                if has_tool_markup("".join(final_parts) + chunk.text):
                    raise EmptyReplyError("Upstream returned tool-call markup instead of an answer")
                if not final_parts and preamble:
                    # Stream-only separator; the persisted answer does not include it.
                    yield TextDelta("\n\n")
                final_parts.append(chunk.text)
                yield TextDelta(chunk.text)
        if not final_parts:
            raise EmptyReplyError("Upstream returned a reply with no text")
        if outcome.citations:
            yield Citations(outcome.citations)
        await self._messages.append_turn(
            conversation_id,
            [HumanMessage(message), ai_call_msg, *tool_messages, AIMessage("".join(final_parts))],
            low_confidence=outcome.pool_rows,
        )
