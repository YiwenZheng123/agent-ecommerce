"""query_faq tool."""

from typing import Annotated, Any

from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, Field, field_validator

from app.knowledge.vector_store import KnowledgeUnavailableError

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
    knowledge = context.knowledge
    if knowledge is None:
        raise KnowledgeUnavailableError("No knowledge retriever configured")
    chunks = await knowledge.search(keyword, top_k=min(knowledge.top_k, context.max_results))
    if not chunks:
        return {"ok": True, "items": [], "truncated": False, "message": "No FAQ matched."}
    # Top-K is itself the cut-off, so the result is never reported as truncated.
    return {
        "ok": True,
        "items": [
            {
                "question": (c.questions.splitlines() or [""])[0],
                "answer": c.answer,
                "category": c.category,
            }
            for c in chunks
        ],
        "truncated": False,
    }
