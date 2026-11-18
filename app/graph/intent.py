"""Intent classifier: one structured-output LLM call returning (intent, confidence); never raises (spec 4.3, 4.4)."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from app.graph.state import INTENTS, OTHER
from app.prompts.intent import INTENT_PROMPT

logger = logging.getLogger("app.graph")


class IntentResult(BaseModel):
    intent: str = Field(description="Exactly one of: " + ", ".join(INTENTS))
    confidence: float = Field(ge=0, le=1, description="How sure you are, from 0 to 1")


@dataclass(frozen=True)
class IntentDecision:
    intent: str
    confidence: float
    error: str | None
    model: str  # "large" | "small"


# classify(resolved_message, history_text) -> IntentDecision
Classifier = Callable[[str, str], Awaitable[IntentDecision]]


def build_classifier(
    model: BaseChatModel,
    method: str,
    *,
    timeout: float,
    min_confidence: float,
    small_model: BaseChatModel | None = None,
    escalate_confidence: float = 0.8,
) -> Classifier:
    """Never raises and never logs user text. Failures give `other` with confidence 0 and the error's type name.

    With `small_model`, it runs first; a confident, valid answer is used, otherwise the large model decides.
    """

    def make_run(llm: BaseChatModel, label: str):
        chain = INTENT_PROMPT | llm.with_structured_output(IntentResult, method=method)

        async def run(message: str, history: str) -> IntentDecision:
            try:
                result = await asyncio.wait_for(
                    chain.ainvoke({"message": message, "history": history}), timeout=timeout
                )
                if not isinstance(result, IntentResult):
                    raise TypeError(f"classifier returned {type(result).__name__}, expected IntentResult")
            except Exception as exc:
                # Type name only: exception text / traceback from the upstream may echo the user's message.
                name = type(exc).__name__
                logger.warning("intent classification failed (%s); using other", name)
                return IntentDecision(OTHER, 0.0, name, label)
            if result.intent not in INTENTS:
                logger.warning("intent classification returned a value outside the enum; using other")
                return IntentDecision(OTHER, 0.0, "out_of_enum", label)
            if result.confidence < min_confidence:
                logger.info("intent=%s confidence=%.2f below %.2f; using other", result.intent, result.confidence, min_confidence)
                return IntentDecision(OTHER, result.confidence, None, label)
            return IntentDecision(result.intent, result.confidence, None, label)

        return run

    large = make_run(model, "large")
    small = make_run(small_model, "small") if small_model is not None else None

    async def classify(message: str, history: str) -> IntentDecision:
        if small is not None:
            first = await small(message, history)
            # A failed small run has error set; a confident answer needs error-free and confidence >= escalate.
            if first.error is None and first.confidence >= escalate_confidence:
                return first
        return await large(message, history)

    return classify
