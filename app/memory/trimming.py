from collections.abc import Sequence

from langchain_core.messages import BaseMessage, trim_messages

from app.memory.tokens import TokenCounter, count_tokens

__all__ = ["TokenCounter", "trim_history"]


def trim_history(
    history: Sequence[BaseMessage],
    budget: int,
    token_counter: TokenCounter = count_tokens,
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
