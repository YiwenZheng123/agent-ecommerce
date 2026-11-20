"""Pure functions that split checkpointed history into turns and layers (ch07 spec §4, §14)."""

import json
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage, trim_messages

from app.memory.tokens import count_text_tokens, count_tokens
from app.repositories.conversations import Anchors

__all__ = [
    "LegacyThreadError",
    "Turn",
    "assign_layers",
    "layer2_overflow_trim",
    "plan_demotion",
    "render_layer2",
    "split_turns",
]


class LegacyThreadError(RuntimeError):
    """The thread's checkpoint predates ch07 (user message id is not a MySQL row id)."""


@dataclass(frozen=True)
class Turn:
    key: int  # db id of the user message
    last_id: int  # db id of the last persisted message of the turn
    messages: list[BaseMessage]


def _numeric_id(message: BaseMessage) -> int | None:
    mid = message.id
    return int(mid) if isinstance(mid, str) and mid.isdigit() else None


def split_turns(messages: Sequence[BaseMessage]) -> list[Turn]:
    """Group messages into turns started by a HumanMessage; messages before the first one are ignored."""
    groups: list[list[BaseMessage]] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            groups.append([message])
        elif groups:
            groups[-1].append(message)
    turns: list[Turn] = []
    for group in groups:
        key = _numeric_id(group[0])
        if key is None:
            raise LegacyThreadError(
                f"user message id {group[0].id!r} is not a database id; "
                "this thread predates ch07, run `make ctx-reset`"
            )
        last_id = key
        for message in group:
            mid = _numeric_id(message)
            if mid is not None:
                last_id = mid
        turns.append(Turn(key=key, last_id=last_id, messages=group))
    return turns


def assign_layers(turns: Sequence[Turn], anchors: Anchors) -> tuple[list[Turn], list[Turn]]:
    """Return (layer2, layer1); turns already summarized (key <= summary_upto) are dropped."""
    layer2 = [t for t in turns if anchors.summary_upto < t.key <= anchors.layer1_from]
    layer1 = [t for t in turns if t.key > anchors.layer1_from]
    return layer2, layer1


def _tool_failed(message: ToolMessage) -> bool:
    if message.status == "error":
        return True
    try:
        parsed = json.loads(message.text if hasattr(message, "text") else str(message.content))
    except (TypeError, ValueError):
        return False
    return isinstance(parsed, dict) and parsed.get("ok") is False


def _text(message: BaseMessage) -> str:
    return message.content if isinstance(message.content, str) else str(message.content)


def _render_turn(turn: Turn, reply_chars: int, tool_inline_tokens: int) -> list[BaseMessage]:
    out: list[BaseMessage] = []
    msgs = turn.messages
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if isinstance(m, AIMessage) and m.tool_calls:
            j = i + 1
            while j < len(msgs) and isinstance(msgs[j], ToolMessage):
                j += 1
            results = [t for t in msgs[i + 1 : j] if isinstance(t, ToolMessage)]
            if sum(count_text_tokens(_text(t)) for t in results) <= tool_inline_tokens:
                out.extend(msgs[i:j])
            else:
                text = _text(m).strip()
                if text:  # the visible reply can sit on the tool-calling step: keep it, cut like any reply
                    out.append(AIMessage(text[:reply_chars] + "…" if len(text) > reply_chars else text))
                by_id = {t.tool_call_id: t for t in results}
                for call in m.tool_calls:
                    result = by_id.get(call["id"])
                    status = "failed" if result is None or _tool_failed(result) else "ok"
                    omitted = count_text_tokens(_text(result)) if result is not None else 0
                    out.append(AIMessage(f"[tool {call['name']} → {status}, ~{omitted} tokens omitted]"))
            i = j
            continue
        if isinstance(m, AIMessage):
            text = _text(m)
            if len(text) > reply_chars:
                out.append(AIMessage(text[:reply_chars] + "…", id=m.id))
            else:
                out.append(m)
        else:
            out.append(m)
        i += 1
    return out


def render_layer2(turns: list[Turn], *, reply_chars: int, tool_inline_tokens: int) -> list[BaseMessage]:
    """Deterministic rule-based truncation of layer-2 turns."""
    rendered: list[BaseMessage] = []
    for turn in turns:
        rendered.extend(_render_turn(turn, reply_chars, tool_inline_tokens))
    return rendered


def plan_demotion(layer1: list[Turn], budget: int, *, keep_last: int = 1) -> int | None:
    """Demote whole oldest turns until layer 1 fits; return the new layer1_from, or None if nothing moves."""
    movable = max(len(layer1) - keep_last, 0)
    moved = 0
    while moved < movable:
        remaining = [m for t in layer1[moved:] for m in t.messages]
        if count_tokens(remaining) <= budget:
            break
        moved += 1
    return layer1[moved - 1].last_id if moved else None


def layer2_overflow_trim(rendered: list[BaseMessage], cap: int) -> list[BaseMessage]:
    """Fallback copy trim: drop oldest whole turns until within cap (anchors and state untouched)."""
    return trim_messages(
        list(rendered),
        max_tokens=cap,
        token_counter=count_tokens,
        strategy="last",
        start_on="human",
        allow_partial=False,
    )
