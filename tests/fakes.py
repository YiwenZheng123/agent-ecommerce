from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field, PrivateAttr


class ScriptedChatModel(BaseChatModel):
    """Test double that streams a fixed list of chunks and records what it receives."""

    chunks: list[str]
    fail_after: int | None = None
    seen_inputs: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-chat-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen_inputs.append(list(messages))
        message = AIMessage(content="".join(self.chunks))
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        self.seen_inputs.append(list(messages))
        for index, text in enumerate(self.chunks):
            if self.fail_after is not None and index >= self.fail_after:
                raise RuntimeError("upstream boom")
            yield ChatGenerationChunk(message=AIMessageChunk(content=text))
        if self.fail_after is not None and self.fail_after >= len(self.chunks):
            raise RuntimeError("upstream boom")

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        self.seen_inputs.append(list(messages))
        for index, text in enumerate(self.chunks):
            if self.fail_after is not None and index >= self.fail_after:
                raise RuntimeError("upstream boom")
            yield ChatGenerationChunk(message=AIMessageChunk(content=text))
        if self.fail_after is not None and self.fail_after >= len(self.chunks):
            raise RuntimeError("upstream boom")


def tool_call_chunks(call_id: str, name: str, args_json: str, index: int = 0) -> list[AIMessageChunk]:
    """Chunks for one streamed tool call: the first carries id and name, the args JSON is split in two."""
    mid = max(1, len(args_json) // 2)
    pieces = [args_json[:mid], args_json[mid:]]
    chunks = []
    for n, piece in enumerate(pieces):
        chunks.append(
            AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": name if n == 0 else None,
                        "args": piece,
                        "id": call_id if n == 0 else None,
                        "index": index,
                        "type": "tool_call_chunk",
                    }
                ],
            )
        )
    return chunks


class ToolScriptedChatModel(BaseChatModel):
    """Test double: each streaming call replays the next scripted list of chunks.

    Records the messages, the tool names (None when no tools are bound) and the tool_choice of every call.
    """

    responses: list[list[AIMessageChunk]]
    fail_on_call: int | None = None
    seen_inputs: list[list[BaseMessage]] = Field(default_factory=list)
    seen_tools: list[list[str] | None] = Field(default_factory=list)
    seen_tool_choice: list[str | None] = Field(default_factory=list)
    seen_max_tokens: list[int | None] = Field(default_factory=list)
    seen_extra_body: list[dict | None] = Field(default_factory=list)
    _calls: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "tool-scripted-chat-model"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable:
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("ToolScriptedChatModel only supports streaming")

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        call = self._calls
        self._calls += 1
        self.seen_inputs.append(list(messages))
        tools = kwargs.get("tools")
        self.seen_tools.append([t["function"]["name"] for t in tools] if tools else None)
        self.seen_tool_choice.append(kwargs.get("tool_choice"))
        self.seen_max_tokens.append(kwargs.get("max_tokens"))
        self.seen_extra_body.append(kwargs.get("extra_body"))
        for n, chunk in enumerate(self.responses[call]):
            yield ChatGenerationChunk(message=chunk)
            if n == 0 and self.fail_on_call == call:
                raise RuntimeError("upstream boom")
