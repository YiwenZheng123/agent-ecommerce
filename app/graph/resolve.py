"""Coreference resolution + rewrite: history window for the prompt and the LLM resolver (spec 5)."""

import asyncio
import logging
from collections.abc import Awaitable, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from pydantic import BaseModel

from app.prompts.resolve import RESOLVE_PROMPT
from app.services.faq_turn import neutralize_history

logger = logging.getLogger("app.graph")

MAX_RESOLVED_CHARS = 300
MAX_HISTORY_CHARS = 500
NO_HISTORY = "(no earlier messages)"


def history_window(messages: list[AnyMessage], turns: int) -> list[dict]:
    """The last `turns` turns as [{"role", "text"}]: customer messages and what the customer saw of each reply.

    A reply is everything the customer saw: the visible text of the tool-calling steps (the agent may write its
    answer on the step that calls offer_human_options) joined with the closing step, as the stream and
    `append_turn` join them ("\\n\\n"). Tool results never appear. Citation markers are stripped
    (neutralize_history) and every text is cut to MAX_HISTORY_CHARS.
    """
    if turns <= 0:
        return []
    entries: list[dict] = []
    pending: list[str] = []  # visible text of tool-calling steps not yet attached to a closing reply

    def flush(closing: str = "") -> None:
        parts = [*pending, *([closing] if closing else [])]
        pending.clear()
        if parts:
            entries.append({"role": "assistant", "text": "\n\n".join(parts)[:MAX_HISTORY_CHARS]})

    for m in neutralize_history(messages):
        if isinstance(m, HumanMessage):
            flush()  # a turn that ended on a tool-calling step (e.g. a paused picker) still showed its text
            entries.append({"role": "user", "text": m.text[:MAX_HISTORY_CHARS]})
        elif isinstance(m, AIMessage) and m.tool_calls:
            if m.text.strip():
                pending.append(m.text.strip())
        elif isinstance(m, AIMessage):
            if pending:
                flush(m.text.strip())
            else:
                entries.append({"role": "assistant", "text": m.text[:MAX_HISTORY_CHARS]})
    flush()
    user_at = [i for i, e in enumerate(entries) if e["role"] == "user"]
    return entries[user_at[-turns] :] if len(user_at) > turns else entries


def format_history(window: list[dict], summary: str | None = None) -> str:
    """The shared resolve / intent history text: an "Earlier summary" line first when the conversation has one."""
    lines = [f"Earlier summary: {summary}"] if summary else []
    lines += [f"{'Customer' if e['role'] == 'user' else 'Assistant'}: {e['text']}" for e in window]
    return "\n".join(lines) if lines else NO_HISTORY


class ResolveResult(BaseModel):
    standard_question: str


# (message, history text from format_history) -> (resolved message, error type name or None)
Resolver = Callable[[str, str], Awaitable[tuple[str, str | None]]]


def build_resolver(model: BaseChatModel, method: str, *, timeout: float) -> Resolver:
    """Never raises and never logs user text: any failure returns the original message plus the error's name."""
    chain = RESOLVE_PROMPT | model.with_structured_output(ResolveResult, method=method)

    async def resolve(message: str, history: str) -> tuple[str, str | None]:
        try:
            result = await asyncio.wait_for(
                chain.ainvoke({"history": history, "message": message}), timeout=timeout
            )
            if not isinstance(result, ResolveResult):
                raise TypeError(f"resolve returned {type(result).__name__}, expected ResolveResult")
        except Exception as exc:
            name = type(exc).__name__
            logger.warning("coreference resolution failed (%s); using the original message", name)
            return message, name
        resolved = result.standard_question.strip()
        if not resolved:
            logger.warning("coreference resolution returned an empty result; using the original message")
            return message, "empty"
        if len(resolved) > MAX_RESOLVED_CHARS:
            logger.warning("coreference resolution returned %d chars; using the original message", len(resolved))
            return message, "too_long"
        return resolved, None

    return resolve
