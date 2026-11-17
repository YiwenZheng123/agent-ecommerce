"""Minimal intent classifier: one structured-output LLM call; any failure maps to UNKNOWN."""

import asyncio
import logging
from collections.abc import Awaitable, Callable

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from app.graph.state import INTENTS, UNKNOWN
from app.prompts.intent import INTENT_PROMPT

logger = logging.getLogger("app.graph")


class IntentResult(BaseModel):
    intent: str = Field(description="Exactly one of: " + ", ".join(INTENTS))


Classifier = Callable[[str, str], Awaitable[str]]


def build_classifier(model: BaseChatModel, method: str, *, timeout: float) -> Classifier:
    """`classify(message, prev_ai_message)` -> one of INTENTS or UNKNOWN; never raises, never logs user text."""
    chain = INTENT_PROMPT | model.with_structured_output(IntentResult, method=method)

    async def classify(message: str, prev_ai_message: str) -> str:
        try:
            result = await asyncio.wait_for(
                chain.ainvoke({"message": message, "prev_ai_message": prev_ai_message}), timeout=timeout
            )
            if not isinstance(result, IntentResult):
                raise TypeError(f"classifier returned {type(result).__name__}, expected IntentResult")
        except Exception as exc:
            # Type name only: exception text / traceback from the upstream may echo the user's message.
            logger.warning("intent classification failed (%s); using unknown", type(exc).__name__)
            return UNKNOWN
        if result.intent not in INTENTS:
            logger.warning("intent classification returned a value outside the enum; using unknown")
            return UNKNOWN
        return result.intent

    return classify
