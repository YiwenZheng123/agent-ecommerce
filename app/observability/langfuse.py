"""Langfuse tracing (ch09 spec section 1): a compile-time callback handler plus one root span per turn.

Observability is a side channel: every Langfuse call is guarded, a failure logs one WARNING and the turn goes
on. Without keys (or with LANGFUSE_ENABLED=false) everything here is a no-op and no client is created.

`propagate_attributes` only reaches observations created after it is entered, so the root span is opened
before the graph runs (the LangChain handler parents the graph's spans on it through the OTel context) and
the intent, known only once the graph has run, is written onto the root span itself at the end.
"""

import logging
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

from app.core.config import Settings

logger = logging.getLogger(__name__)

ROOT_SPAN_NAME = "chat_turn"
TRACE_TAG = "ch09"  # spec 1: every turn trace is tagged with the chapter
FEEDBACK_SCORE_NAME = "user_feedback"
# Per-request timeout (seconds) of span export and score ingestion: bounds the shutdown flush when Langfuse is down.
EXPORT_TIMEOUT_SECONDS = 2


class TurnSpan:
    """The root span of one turn; `finish` writes its metadata and intent tag and returns the trace id."""

    def __init__(self, span: Any = None) -> None:
        self._span = span

    def finish(self, metadata: dict, intent: str | None) -> str | None:
        if self._span is None:
            return None
        try:
            from langfuse import propagate_attributes

            self._span.update(metadata=metadata)
            if intent:
                # Called while the root span is the active span: the tag lands on it (trace-level attribute).
                with propagate_attributes(tags=[TRACE_TAG, f"intent:{intent}"]):
                    pass
            return self._span.trace_id
        except Exception as exc:
            logger.warning("langfuse finish failed with %s", type(exc).__name__)
            return None


_NOOP_SPAN = TurnSpan()


class Tracing:
    def __init__(self, client: Any = None, handler: Any = None) -> None:
        self._client = client
        self._handler = handler

    @classmethod
    def from_settings(cls, settings: Settings) -> "Tracing":
        """Disabled unless LANGFUSE_ENABLED and both keys are set; a client that fails to build disables it."""
        public_key = settings.langfuse_public_key
        secret_key = settings.langfuse_secret_key
        if not (settings.langfuse_enabled and public_key and secret_key):
            return cls()
        try:
            from langfuse import Langfuse
            from langfuse.langchain import CallbackHandler

            client = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                base_url=settings.langfuse_base_url,
                timeout=EXPORT_TIMEOUT_SECONDS,
            )
            # The handler resolves the client registered under this public key.
            handler = CallbackHandler(public_key=public_key)
        except Exception as exc:
            logger.warning("langfuse init failed with %s, tracing disabled", type(exc).__name__)
            return cls()
        logger.info("langfuse tracing enabled base_url=%s", settings.langfuse_base_url)
        return cls(client, handler)

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def callbacks(self) -> list:
        return [self._handler] if self.enabled and self._handler is not None else []

    @contextmanager
    def turn(self, conversation_id: int, user_id: str) -> Iterator[TurnSpan]:
        """Open the turn's root span as the current span; exceptions of the traced code still propagate."""
        if not self.enabled:
            yield _NOOP_SPAN
            return
        stack = ExitStack()
        try:
            from langfuse import propagate_attributes

            span = stack.enter_context(self._client.start_as_current_observation(name=ROOT_SPAN_NAME, as_type="span"))
            stack.enter_context(
                propagate_attributes(
                    user_id=user_id, session_id=str(conversation_id), trace_name=ROOT_SPAN_NAME, tags=[TRACE_TAG]
                )
            )
            handle = TurnSpan(span)
        except Exception as exc:
            logger.warning("langfuse turn span failed with %s", type(exc).__name__)
            self._close(stack)
            handle = _NOOP_SPAN
        try:
            yield handle
        finally:
            self._close(stack)

    @staticmethod
    def _close(stack: ExitStack) -> None:
        try:
            stack.close()
        except Exception as exc:
            logger.warning("langfuse span close failed with %s", type(exc).__name__)

    def score_feedback(self, trace_id: str, value: int) -> None:
        if not self.enabled:
            return
        try:
            self._client.create_score(name=FEEDBACK_SCORE_NAME, value=value, trace_id=trace_id, data_type="NUMERIC")
        except Exception as exc:
            logger.warning("langfuse score failed with %s", type(exc).__name__)

    def shutdown(self) -> None:
        """Flush pending spans and scores (blocking: call it off the event loop)."""
        if not self.enabled:
            return
        try:
            self._client.shutdown()
        except Exception as exc:
            logger.warning("langfuse shutdown failed with %s", type(exc).__name__)
