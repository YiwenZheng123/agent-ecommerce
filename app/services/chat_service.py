from collections.abc import AsyncIterator

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.prompts import ChatPromptTemplate

from app.memory.store import SessionStore
from app.memory.trimming import TokenCounter, trim_history


class EmptyReplyError(Exception):
    """The upstream stream finished without producing any text."""


class ChatService:
    def __init__(
        self,
        model: BaseChatModel,
        store: SessionStore,
        prompt: ChatPromptTemplate,
        history_token_budget: int,
        token_counter: TokenCounter = count_tokens_approximately,
    ) -> None:
        self._chain = prompt | model
        self._store = store
        self._budget = history_token_budget
        self._token_counter = token_counter

    async def stream_reply(self, session_id: str, message: str) -> AsyncIterator[str]:
        """Stream the reply text; persist the turn only if the stream finishes normally.

        Errors propagate unchanged, and closing/cancelling the generator early leaves
        the history untouched.
        """
        history = trim_history(
            self._store.get(session_id), self._budget, self._token_counter
        )
        parts: list[str] = []
        async for chunk in self._chain.astream({"history": history, "input": message}):
            text = chunk.text
            if text:
                parts.append(text)
                yield text
        if not parts:
            raise EmptyReplyError("Upstream returned a reply with no text")
        self._store.append(
            session_id, [HumanMessage(message), AIMessage("".join(parts))]
        )
