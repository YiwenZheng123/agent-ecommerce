from collections.abc import Callable, Sequence

from langchain_core.messages import BaseMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately

TokenCounter = Callable[[list[BaseMessage]], int]


def trim_history(
    history: Sequence[BaseMessage],
    budget: int,
    token_counter: TokenCounter = count_tokens_approximately,
) -> list[BaseMessage]:
    """Keep the most recent messages within the token budget, starting on a human turn."""
    return trim_messages(
        list(history),
        max_tokens=budget,
        token_counter=token_counter,
        strategy="last",
        start_on="human",
        allow_partial=False,
    )
