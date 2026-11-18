from langchain_openai import ChatOpenAI

from app.core.config import Settings


def get_chat_model(
    settings: Settings,
    *,
    temperature: float | None = None,
    stream_usage: bool = False,
    model: str | None = None,
) -> ChatOpenAI:
    return ChatOpenAI(
        model=model or settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout,
        extra_body=settings.llm_extra_body,
        temperature=settings.llm_temperature if temperature is None else temperature,
        # Streamed responses carry usage_metadata only when this is on (the agent's token budget uses it).
        stream_usage=stream_usage,
    )
