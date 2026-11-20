"""The single token-counting entry point; nothing else under app/ may call count_tokens_approximately."""

import math
from collections.abc import Callable, Sequence

from langchain_core.messages import BaseMessage
from langchain_core.messages.utils import count_tokens_approximately

TokenCounter = Callable[[list[BaseMessage]], int]

DEFAULT_CHARS_PER_TOKEN = 3.0  # calibrated by `make eval-tokens` (ch07 Task 12)
_chars_per_token = DEFAULT_CHARS_PER_TOKEN


def configure(chars_per_token: float) -> None:
    """Set the process-wide characters-per-token divisor (called once at startup)."""
    global _chars_per_token
    _chars_per_token = chars_per_token


def count_tokens(messages: Sequence[BaseMessage]) -> int:
    return count_tokens_approximately(list(messages), chars_per_token=_chars_per_token)


def count_text_tokens(text: str) -> int:
    """Same divisor and per-message rounding as count_tokens, without role/overhead."""
    return math.ceil(len(text) / _chars_per_token)
