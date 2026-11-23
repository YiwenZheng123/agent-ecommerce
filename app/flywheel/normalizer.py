"""One structured-output LLM call: normalize a colloquial question and dedup it against prefiltered candidates."""

import asyncio
import logging
from collections.abc import Awaitable, Callable

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from app.flywheel.candidates import Candidate
from app.prompts.flywheel import FLYWHEEL_PROMPT

logger = logging.getLogger(__name__)


class NormalizeError(Exception):
    """The normalize+dedup call failed; the caller leaves the pool row unprocessed so a backfill retries it."""


class NormalizeResult(BaseModel):
    normalized_question: str
    suggested_answer: str
    matched_question_id: int | None = None


Normalizer = Callable[[str, list[Candidate]], Awaitable[NormalizeResult]]


def render_candidates(candidates: list[Candidate]) -> str:
    if not candidates:
        return "(none)"
    return "\n".join(f"[{c.id}] {c.question}" for c in candidates)


def build_normalizer(model: BaseChatModel, method: str, *, timeout: float) -> Normalizer:
    """Unlike the self-check this does NOT fail open: any failure raises NormalizeError."""
    chain = FLYWHEEL_PROMPT | model.with_structured_output(NormalizeResult, method=method)

    async def normalize(text: str, candidates: list[Candidate]) -> NormalizeResult:
        try:
            result = await asyncio.wait_for(
                chain.ainvoke({"question": text, "candidates": render_candidates(candidates)}), timeout=timeout
            )
        except Exception as exc:
            logger.warning("flywheel normalize failed: %s", type(exc).__name__)
            raise NormalizeError(type(exc).__name__) from exc
        if not isinstance(result, NormalizeResult):
            raise NormalizeError(f"unexpected result type {type(result).__name__}")
        if result.matched_question_id is not None and result.matched_question_id not in {c.id for c in candidates}:
            result = result.model_copy(update={"matched_question_id": None})
        return result

    return normalize
