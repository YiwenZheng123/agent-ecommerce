"""query_faq tool."""

from typing import Annotated, Any

from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, Field, field_validator

from app.repositories.faq import FaqRepository
from app.tools.definitions.results import truncation_hint

_KEYWORD_PATTERN = r"^[A-Za-z][A-Za-z'-]*( [A-Za-z][A-Za-z'-]*){0,2}$"


class QueryFaqArgs(BaseModel):
    keyword: str = Field(
        pattern=_KEYWORD_PATTERN,
        description="1-3 English keywords distilled from the user's question, e.g. 'return policy'.",
    )
    context: Annotated[Any, InjectedToolArg]

    @field_validator("keyword", mode="before")
    @classmethod
    def _strip_keyword(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


@tool(args_schema=QueryFaqArgs)
async def query_faq(keyword: str, context: Any = None) -> dict:
    """Search the FAQ for store policies and common questions.

    Distill the user's question into 1-3 English keywords (e.g. "return", "shipping time").
    Call this for questions about returns, refunds, shipping, payment or other store policies.
    """
    max_results = context.max_results
    items = await FaqRepository(context.session_factory).search(keyword, max_results + 1)
    if not items:
        return {"ok": True, "items": [], "truncated": False, "message": "No FAQ matched."}
    truncated = len(items) > max_results
    result: dict = {
        "ok": True,
        "items": [
            {"question": i.question, "answer": i.answer, "category": i.category}
            for i in items[:max_results]
        ],
        "truncated": truncated,
    }
    if truncated:
        result["hint"] = truncation_hint(max_results)
    return result
