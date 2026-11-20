"""Background, append-only conversation summarizer (spec 7). The user's turn never waits on it."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from langchain_core.language_models import BaseChatModel

from app.prompts.summary import build_summary_messages
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.summaries import SummaryRepository

logger = logging.getLogger(__name__)

# (this batch's dialogue text, older segments as background) -> the new segment
SummarizeFn = Callable[[str, list[str]], Awaitable[str]]

_ROLE_LABEL = {"user": "用户", "assistant": "客服"}


def build_summarize_fn(model: BaseChatModel, timeout: float, max_chars: int) -> SummarizeFn:
    async def summarize(dialogue: str, background: list[str]) -> str:
        reply = await asyncio.wait_for(model.ainvoke(build_summary_messages(dialogue, background, max_chars)), timeout=timeout)
        content = reply.content
        if isinstance(content, list):  # content blocks: keep the text ones
            content = "".join(b if isinstance(b, str) else b.get("text", "") for b in content)
        return content

    return summarize


class Summarizer:
    def __init__(
        self,
        summarize: SummarizeFn,
        messages: MessageRepository,
        conversations: ConversationRepository,
        summaries: SummaryRepository,
        *,
        max_chars: int,
        inject_segments: int,
        inject_max_tokens: int,
    ) -> None:
        self._summarize = summarize
        self._messages = messages
        self._conversations = conversations
        self._summaries = summaries
        self._max_chars = max_chars
        self._inject_segments = inject_segments
        self._inject_max_tokens = inject_max_tokens
        self._tasks: dict[int, asyncio.Task] = {}

    def running(self, conversation_id: int) -> bool:
        task = self._tasks.get(conversation_id)
        return task is not None and not task.done()

    def schedule(self, conversation_id: int, upto: int, layer1_from: int) -> bool:
        """Start a background summary of messages (upto, layer1_from]; False when one is already running."""
        if self.running(conversation_id):
            logger.info("summary skip conversation=%s reason=running", conversation_id)
            return False
        task = asyncio.create_task(self._run(conversation_id, upto, layer1_from))
        self._tasks[conversation_id] = task
        task.add_done_callback(lambda t: self._forget(conversation_id, t))
        return True

    def _forget(self, conversation_id: int, task: asyncio.Task) -> None:
        if self._tasks.get(conversation_id) is task:
            del self._tasks[conversation_id]

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    async def _run(self, conversation_id: int, upto: int, layer1_from: int) -> None:
        started = time.monotonic()

        def elapsed_ms() -> int:
            return int((time.monotonic() - started) * 1000)

        logger.info("summary start conversation=%s 区间=(%s,%s]", conversation_id, upto, layer1_from)
        try:
            if (await self._conversations.get_anchors(conversation_id)).summary_upto >= layer1_from:
                logger.info("summary skip conversation=%s reason=covered", conversation_id)
                return
            rows = await self._messages.load_range(conversation_id, upto, layer1_from)
            if not rows:
                logger.info("summary skip conversation=%s reason=empty", conversation_id)
                return
            background = await self._summaries.recent(conversation_id, self._inject_segments)
            dialogue = "\n".join(f"{_ROLE_LABEL.get(role, role)}：{content}" for _, role, content in rows)
            text = (await self._summarize(dialogue, background) or "").strip()
            if not text or len(text) > self._max_chars or len(text) >= len(dialogue):
                logger.warning(
                    "summary failed conversation=%s reason=too_long chars=%d latency_ms=%d",
                    conversation_id,
                    len(text),
                    elapsed_ms(),
                )
                return
            from_id = rows[0][0]
            seq = await self._summaries.append_segment(
                conversation_id,
                from_msg_id=from_id,
                upto_msg_id=layer1_from,
                content=text,
                inject_segments=self._inject_segments,
                inject_max_tokens=self._inject_max_tokens,
            )
            if seq is None:
                logger.info("summary skip conversation=%s reason=race", conversation_id)
                return
            logger.info(
                "summary done conversation=%s 第%d段 区间=[%s,%s] chars=%d latency_ms=%d",
                conversation_id,
                seq,
                from_id,
                layer1_from,
                len(text),
                elapsed_ms(),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "summary failed conversation=%s reason=%s latency_ms=%d", conversation_id, type(exc).__name__, elapsed_ms()
            )
