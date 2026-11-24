"""Stream events and upstream-reply helpers shared by the graph runner, the agent subgraph, SSE and evals.

Moved out of the removed ch01 ChatService (ch09): the LangGraph runner is the only chat path now.
"""

import json
from dataclasses import dataclass
from typing import Literal

from app.knowledge.citations import Citation

_INVALID_ARGS = json.dumps({"ok": False, "error": "Invalid tool arguments (not valid JSON)."})
INVALID_ARGS = _INVALID_ARGS  # public alias, used by the agent subgraph
_TOO_MANY_CALLS = json.dumps({"ok": False, "error": "Too many tool calls in one turn"})


# Some upstreams (DeepSeek) emit tool calls as raw text markup when they cannot make a real one.
_TOOL_MARKUP_MARKERS = ("DSML", "<｜")


def has_tool_markup(text: str) -> bool:
    """True if the text contains an upstream's raw tool-call markup instead of a real answer."""
    return any(marker in text for marker in _TOOL_MARKUP_MARKERS)


class EmptyReplyError(Exception):
    """The upstream stream finished without producing any text (or only tool-call markup)."""


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolStatus:
    call_id: str
    name: str
    status: Literal["running", "done"]
    ok: bool | None


@dataclass(frozen=True)
class Citations:
    """Every citable FAQ evidence item of the turn; sent after the answer, before the stream ends."""

    items: list[Citation]


ChatEvent = TextDelta | ToolStatus | Citations
