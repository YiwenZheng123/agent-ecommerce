"""prepare_context: the graph entry node that builds this turn's layered history view (ch07 spec 6.2, 9, 14).

Splits the checkpointed history into summarized / layer 2 / layer 1 by the conversation's anchors, demotes
over-budget layer-1 turns synchronously (anchor only), schedules a background summary when layer 2 is over
budget (never awaited), trims a copy of layer 2 when the summary lags far behind, and logs `history_ctx` (shape only, no text).
"""

import logging

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from app.graph.nodes import Node
from app.graph.state import TurnState, visit
from app.memory.budget import Budget
from app.memory.layers import (
    LegacyThreadError,
    Turn,
    assign_layers,
    layer2_overflow_trim,
    plan_demotion,
    render_layer2,
    split_turns,
)
from app.memory.summarizer import Summarizer
from app.memory.tokens import count_tokens
from app.repositories.conversations import ConversationRepository
from app.services.faq_turn import neutralize_history

logger = logging.getLogger("app.graph")
# The only logger allowed to carry user text (spec 9).
context_logger = logging.getLogger("app.context")

_ROLE = {"human": "user", "ai": "assistant", "tool": "tool", "system": "system"}


def _flatten(turns: list[Turn]) -> list[BaseMessage]:
    return [m for t in turns for m in t.messages]


def context_line(message: BaseMessage) -> str:
    """One message as role + token count (+ tool names). Since ch09 the text itself is never logged."""
    line = f"  [{_ROLE.get(message.type, message.type)}] ({count_tokens([message])} tokens)"
    if isinstance(message, AIMessage) and message.tool_calls:
        line += f" <tool_calls: {','.join(c['name'] for c in message.tool_calls)}>"
    elif isinstance(message, ToolMessage) and message.name:
        line += f" <{message.name}>"
    return line


def _log_history_ctx(conversation_id: int, summary: str | None, window: list[BaseMessage], tokens: int) -> None:
    """`history_ctx` every turn: the history's shape (summary length, window size, per-message role and tokens)."""
    header = (
        f"history_ctx conversation={conversation_id} summary_chars={len(summary) if summary else 0} "
        f"window_msgs={len(window)} tokens≈{tokens}"
    )
    context_logger.info("\n".join([header, *(context_line(m) for m in window)]))


def make_prepare_context(
    conversations: ConversationRepository,
    summarizer: Summarizer,
    budget: Budget,
    *,
    reply_chars: int,
    tool_inline_tokens: int,
) -> Node:
    async def prepare_context(state: TurnState) -> dict:
        trace = visit(state, "prepare_context")
        conversation_id = state["conversation_id"]
        anchors = await conversations.get_anchors(conversation_id)
        if anchors.summary_upto > anchors.layer1_from:
            raise AssertionError(
                f"anchor invariant broken: summary_upto {anchors.summary_upto} > layer1_from {anchors.layer1_from}"
            )
        try:
            # `messages` holds earlier turns only: this turn's user message lives in turn_messages until log_turn.
            turns = split_turns(state.get("messages", []))
        except LegacyThreadError:
            logger.error(
                "prepare_context conversation=%s: checkpoint predates ch07, run `make ctx-reset`", conversation_id
            )
            raise
        layer2_turns, layer1_turns = assign_layers(turns, anchors)
        layer1_from = anchors.layer1_from

        # Step 3: layer 1 over budget -> demote whole oldest turns into layer 2 (anchor only, synchronous).
        layer1_tokens = count_tokens(_flatten(layer1_turns))
        if layer1_tokens > budget.layer1:
            # keep_last=0: the current, unfinished turn is not in `messages`, so every listed turn is complete.
            new_from = plan_demotion(layer1_turns, budget.layer1, keep_last=0)
            if new_from is not None:
                moved = [t for t in layer1_turns if t.key <= new_from]
                layer1_turns = [t for t in layer1_turns if t.key > new_from]
                layer2_turns = [*layer2_turns, *moved]
                await conversations.set_layer1_from(conversation_id, new_from)
                before, layer1_tokens = layer1_tokens, count_tokens(_flatten(layer1_turns))
                logger.info(
                    "层1 降级 %d→%d 轮数=%d 层1 %d→%d token 预算=%d conversation=%s",
                    layer1_from,
                    new_from,
                    len(moved),
                    before,
                    layer1_tokens,
                    budget.layer1,
                    conversation_id,
                )
                layer1_from = new_from
        layer1 = _flatten(layer1_turns)

        # Step 4: layer 2 over budget -> schedule a summary of (summary_upto, layer1_from]; never awaited.
        # Citation markers go before the rule cut (ch05 neutralize_history), so a half-cut "[1" cannot survive.
        layer2 = render_layer2(
            [Turn(t.key, t.last_id, neutralize_history(t.messages)) for t in layer2_turns],
            reply_chars=reply_chars,
            tool_inline_tokens=tool_inline_tokens,
        )
        layer2_tokens = count_tokens(layer2)
        if layer2_tokens > budget.layer2:
            # Spec 3.5: rows older than the checkpoint's first turn (a conversation continued after
            # `make ctx-reset`) are not part of this context, so the summary never reaches below that turn.
            # layer2 is non-empty here, so turns is too; turns[0].key is its user message's db id.
            upto = max(anchors.summary_upto, turns[0].key - 1)
            logger.info(
                "summary trigger 层2 约 %d token > 预算 %d 区间=(%d,%d] conversation=%s",
                layer2_tokens,
                budget.layer2,
                upto,
                layer1_from,
                conversation_id,
            )
            summarizer.schedule(conversation_id, upto, layer1_from)
        # Spec 14: the summary keeps failing / lagging -> trim a copy (anchors and State untouched).
        cap = 2 * budget.layer2
        if layer2_tokens > cap:
            layer2 = layer2_overflow_trim(layer2, cap)
            before, layer2_tokens = layer2_tokens, count_tokens(layer2)
            logger.info("层2 兜底裁剪 %d→%d token conversation=%s", before, layer2_tokens, conversation_id)

        # Step 5: every turn, whatever route it takes later.
        _log_history_ctx(conversation_id, anchors.summary, [*layer2, *layer1], layer2_tokens + layer1_tokens)
        return {
            **trace,
            "context": {
                "summary": anchors.summary,
                "layer2": layer2,
                "layer1": layer1,
                "layer2_tokens": layer2_tokens,
                "layer1_tokens": layer1_tokens,
                "summary_upto": anchors.summary_upto,
                "layer1_from": layer1_from,
            },
        }

    return prepare_context
