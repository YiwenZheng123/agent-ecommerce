"""Per-lookup self-check: is each query_faq call's evidence enough to answer its sub-question (spec 8.1)."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from app.prompts.self_check import SELF_CHECK_PROMPT

if TYPE_CHECKING:
    from app.services.faq_turn import FaqCall

logger = logging.getLogger(__name__)

UNAVAILABLE_REASON = "self-check unavailable"


@dataclass(frozen=True)
class FaqCheck:
    call_id: str
    useful: bool
    reason: str


SelfChecker = Callable[[str, list["FaqCall"]], Awaitable[dict[str, FaqCheck]]]


class CallCheck(BaseModel):
    call_id: str
    useful: bool
    reason: str


class SelfCheckResult(BaseModel):
    checks: list[CallCheck]


def render_lookups(calls: list["FaqCall"]) -> str:
    blocks = []
    for call in calls:
        evidence = "\n".join(
            f"[{item['n']}] Q: {item['question']}\n    A: {item['answer']}" for item in call.payload.get("items", [])
        )
        blocks.append(f"=== lookup id: {call.call_id} ===\nsub-question: {call.question}\nevidence:\n{evidence}")
    return "\n\n".join(blocks)


def build_self_checker(model: BaseChatModel, method: str, *, timeout: float) -> SelfChecker:
    """`timeout` (seconds) bounds the LLM call; a timeout fails open like any other failure.

    Every fail-open logs exactly one WARNING starting with "self-check" (one per failed call, or one per lookup
    left without a verdict), so the eval report can count them.
    """
    chain = SELF_CHECK_PROMPT | model.with_structured_output(SelfCheckResult, method=method)

    async def check(raw_question: str, calls: list["FaqCall"]) -> dict[str, FaqCheck]:
        if not calls:
            return {}
        got: dict[str, CallCheck] = {}
        failed = False
        try:
            result = await asyncio.wait_for(
                chain.ainvoke({"question": raw_question, "lookups": render_lookups(calls)}), timeout=timeout
            )
            if not isinstance(result, SelfCheckResult):
                raise TypeError(f"self-check returned {type(result).__name__}, expected SelfCheckResult")
            got = {c.call_id: c for c in result.checks}
        except Exception:
            # Spec 8.1: a broken self-check never refuses an answerable question.
            failed = True
            logger.warning("self-check failed; treating every FAQ lookup as useful", exc_info=True)
        checks: dict[str, FaqCheck] = {}
        for call in calls:
            c = got.get(call.call_id)
            if c is None:
                if not failed:
                    logger.warning(
                        "self-check returned no verdict for lookup %s; treating it as useful", call.call_id
                    )
                checks[call.call_id] = FaqCheck(call.call_id, True, UNAVAILABLE_REASON)
            else:
                checks[call.call_id] = FaqCheck(call.call_id, c.useful, c.reason.strip())
        return checks

    return check
