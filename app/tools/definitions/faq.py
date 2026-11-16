"""query_faq tool."""

from typing import Annotated, Any, Literal

from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, Field, field_validator

from app.knowledge.citations import number_evidence
from app.knowledge.vector_store import KnowledgeUnavailableError

# "general" is deliberately absent: the model never asks for it, the pipeline adds it to every filter.
ProductCategory = Literal["electronics", "apparel", "home", "beauty", "sports", "books"]


class QueryFaqArgs(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=300,
        description="The customer's question, as they asked it (in English). Do not reduce it to keywords.",
    )
    product_category: ProductCategory | None = Field(
        default=None,
        description="Only when the conversation makes the product category clear; otherwise leave it out.",
    )
    context: Annotated[Any, InjectedToolArg]

    @field_validator("question", mode="before")
    @classmethod
    def _strip_question(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


@tool(args_schema=QueryFaqArgs)
async def query_faq(question: str, product_category: str | None = None, context: Any = None) -> dict:
    """Search the knowledge base for store policies, FAQs and product guides.

    Pass the customer's question as they asked it (in English), do not reduce it to keywords.
    Set product_category only when the conversation makes the product category clear.
    Call this for questions about returns, refunds, shipping, payment or other store policies,
    and for product specification, usage, compatibility, care or travel questions
    (e.g. "does it work with a Mac?", "can I take it on a plane?").
    Use query_product instead only to search the catalog or to check price and stock.
    """
    pipeline = context.knowledge
    if pipeline is None:
        raise KnowledgeUnavailableError("No retrieval pipeline configured")
    result = await pipeline.run(question, product_category=product_category)
    if result.status == "low_confidence":
        return {
            "ok": True,
            "evidence": "low_confidence",
            "standard_question": result.standard_question,
            "top_score": result.top_score,
            "threshold": pipeline.min_rerank_score,
            "items": [],
            "message": "No reliable FAQ evidence.",
        }
    return {
        "ok": True,
        "evidence": "sufficient",
        "standard_question": result.standard_question,
        "items": [c.to_dict() for c in number_evidence(result.items)],
    }
