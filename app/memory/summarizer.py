"""Background, append-only conversation summarizer (spec 7). The user's turn never waits on it."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from langchain_core.language_models import BaseChatModel

from app.memory.tokens import count_text_tokens
from app.prompts.summary import build_compress_messages, build_summary_messages
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.summaries import SummaryRepository

logger = logging.getLogger(__name__)

# (this batch's dialogue text, older segments as background) -> the new segment
SummarizeFn = Callable[[str, list[str]], Awaitable[str]]
# (over-long draft, target_chars) -> the compressed draft (user decisions 2026-11-20)
CompressFn = Callable[[str, int], Awaitable[str]]
COMPRESS_MAX_ROUNDS = 3
# The compress step is asked for 60% of max_chars: aimed at the limit itself, the model returns a draft that is only
# slightly over it unchanged. Acceptance is still len(text) <= max_chars.
COMPRESS_TARGET_RATIO = 0.6
# M1 back-off (user decision 2026-11-20): after the n-th consecutive failure skip the next min(2**(n-1), 8) triggers.
BACKOFF_MAX_SKIPS = 8


def backoff_skips(failures: int) -> int:
    return min(2 ** (failures - 1), BACKOFF_MAX_SKIPS)


def compress_target(max_chars: int) -> int:
    return int(max_chars * COMPRESS_TARGET_RATIO)

_ROLE_LABEL = {"user": "用户", "assistant": "客服"}


Row = tuple[int, str, str]  # (message id, role, content) as MessageRepository.load_range returns it


def _line(role: str, content: str) -> str:
    return f"{_ROLE_LABEL.get(role, role)}：{content}"


def cap_batch(rows: list[Row], max_tokens: int) -> tuple[list[Row], bool]:
    """Keep the oldest whole turns whose dialogue text fits max_tokens, at least one turn (M1 fix 2026-11-20).

    A turn starts at a user row; rows before the first user row belong to the first turn. Returns (kept, capped)."""
    turns: list[list[Row]] = []
    for row in rows:
        if not turns or (row[1] == "user" and any(r[1] == "user" for r in turns[-1])):
            turns.append([row])
        else:
            turns[-1].append(row)
    kept: list[Row] = []
    used = 0
    for i, turn in enumerate(turns):
        cost = count_text_tokens("\n".join(_line(role, content) for _, role, content in turn))
        if i > 0 and used + cost > max_tokens:
            return kept, True
        kept.extend(turn)
        used += cost
    return kept, False


def _text(content) -> str:
    if isinstance(content, list):  # content blocks: keep the text ones
        content = "".join(b if isinstance(b, str) else b.get("text", "") for b in content)
    return content


def build_summarize_fn(model: BaseChatModel, timeout: float, max_chars: int) -> SummarizeFn:
    async def summarize(dialogue: str, background: list[str]) -> str:
        reply = await asyncio.wait_for(model.ainvoke(build_summary_messages(dialogue, background, max_chars)), timeout=timeout)
        return _text(reply.content)

    return summarize


def build_compress_fn(model: BaseChatModel, timeout: float) -> CompressFn:
    async def compress(draft: str, target_chars: int) -> str:
        reply = await asyncio.wait_for(model.ainvoke(build_compress_messages(draft, target_chars)), timeout=timeout)
        return _text(reply.content)

    return compress


def summary_ok(text: str, dialogue: str, max_chars: int) -> bool:
    """Non-empty, within max_chars and shorter than the source (spec 7.1 step 5)."""
    return bool(text) and len(text) <= max_chars and len(text) < len(dialogue)


async def summarize_batch(
    summarize: SummarizeFn,
    compress: CompressFn | None,
    dialogue: str,
    background: list[str],
    max_chars: int,
) -> tuple[str, list[tuple[int, int]]]:
    """Summarize one batch; while the draft is over max_chars, compress the latest draft again, at most
    COMPRESS_MAX_ROUNDS times (user decision 2026-11-20: one call only cuts about 20-30%). Returns (text, rounds) with
    (chars_before, chars_after) per compress round. The caller validates the final text with summary_ok."""
    text = (await summarize(dialogue, background) or "").strip()
    rounds: list[tuple[int, int]] = []
    while compress is not None and len(text) > max_chars and len(rounds) < COMPRESS_MAX_ROUNDS:
        before = len(text)
        text = (await compress(text, compress_target(max_chars)) or "").strip()
        rounds.append((before, len(text)))
    return text, rounds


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
        batch_max_tokens: int,
        compress: CompressFn | None = None,
    ) -> None:
        self._summarize = summarize
        self._compress = compress
        self._messages = messages
        self._conversations = conversations
        self._summaries = summaries
        self._max_chars = max_chars
        self._inject_segments = inject_segments
        self._inject_max_tokens = inject_max_tokens
        self._batch_max_tokens = batch_max_tokens
        self._tasks: dict[int, asyncio.Task] = {}
        # In-memory per process, cleared on restart: consecutive failures and triggers still to skip.
        self._failures: dict[int, int] = {}
        self._skips: dict[int, int] = {}

    def running(self, conversation_id: int) -> bool:
        task = self._tasks.get(conversation_id)
        return task is not None and not task.done()

    def schedule(self, conversation_id: int, upto: int, layer1_from: int) -> bool:
        """Start a background summary of messages (upto, layer1_from]; False when one is already running."""
        if self.running(conversation_id):
            logger.info("summary skip conversation=%s reason=running", conversation_id)
            return False
        remaining = self._skips.get(conversation_id, 0)
        if remaining > 0:
            self._skips[conversation_id] = remaining - 1
            logger.info("summary skip conversation=%s reason=backoff remaining=%d", conversation_id, remaining - 1)
            return False
        task = asyncio.create_task(self._run(conversation_id, upto, layer1_from))
        self._tasks[conversation_id] = task
        task.add_done_callback(lambda t: self._forget(conversation_id, t))
        return True

    def backoff_remaining(self, conversation_id: int) -> int:
        return self._skips.get(conversation_id, 0)

    def _record_failure(self, conversation_id: int) -> None:
        failures = self._failures.get(conversation_id, 0) + 1
        self._failures[conversation_id] = failures
        self._skips[conversation_id] = backoff_skips(failures)

    def _record_success(self, conversation_id: int) -> None:
        self._failures.pop(conversation_id, None)
        self._skips.pop(conversation_id, None)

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

        try:
            # The caller's upto can be stale: an earlier task may have advanced the anchor after prepare_context read
            # it. Start from the fresher of the two so no message is summarized into two segments.
            fresh = (await self._conversations.get_anchors(conversation_id)).summary_upto
            lower = max(upto, fresh)
            rows = [] if fresh >= layer1_from else await self._messages.load_range(conversation_id, lower, layer1_from)
            # M1: one segment covers at most batch_max_tokens of dialogue; the rest waits for the next segment.
            rows, capped = cap_batch(rows, self._batch_max_tokens)
            seg_upto = rows[-1][0] if capped else layer1_from
            logger.info(
                "summary start conversation=%s 区间=(%s,%s] capped=%d", conversation_id, lower, seg_upto, int(capped)
            )
            if fresh >= layer1_from:
                logger.info("summary skip conversation=%s reason=covered", conversation_id)
                return
            if not rows:
                logger.info("summary skip conversation=%s reason=empty", conversation_id)
                return
            background = await self._summaries.recent(conversation_id, self._inject_segments)
            dialogue = "\n".join(_line(role, content) for _, role, content in rows)
            text, rounds = await summarize_batch(
                self._summarize, self._compress, dialogue, background, self._max_chars
            )
            for k, (before, after) in enumerate(rounds, start=1):
                logger.info(
                    "summary compress conversation=%s round=%d target=%d chars_before=%d chars_after=%d",
                    conversation_id,
                    k,
                    compress_target(self._max_chars),
                    before,
                    after,
                )
            if not summary_ok(text, dialogue, self._max_chars):
                logger.warning(
                    "summary failed conversation=%s reason=%s chars=%d latency_ms=%d",
                    conversation_id,
                    "too_long" if text else "empty",
                    len(text),
                    elapsed_ms(),
                )
                self._record_failure(conversation_id)
                return
            from_id = rows[0][0]
            seq = await self._summaries.append_segment(
                conversation_id,
                from_msg_id=from_id,
                upto_msg_id=seg_upto,
                content=text,
                inject_segments=self._inject_segments,
                inject_max_tokens=self._inject_max_tokens,
            )
            if seq is None:
                logger.info("summary skip conversation=%s reason=race", conversation_id)
                return
            self._record_success(conversation_id)
            logger.info(
                "summary done conversation=%s 第%d段 区间=[%s,%s] chars=%d latency_ms=%d",
                conversation_id,
                seq,
                from_id,
                seg_upto,
                len(text),
                elapsed_ms(),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "summary failed conversation=%s reason=%s latency_ms=%d", conversation_id, type(exc).__name__, elapsed_ms()
            )
            self._record_failure(conversation_id)
