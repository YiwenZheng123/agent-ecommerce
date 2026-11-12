"""query_product tool."""

from typing import Annotated, Any, Literal

from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, Field, field_validator, model_validator

from app.tools.definitions.results import truncation_hint
from app.tools.mock_data import CATEGORIES, search_products


class QueryProductArgs(BaseModel):
    keyword: str | None = Field(
        default=None, description="Text to look for in product names and descriptions."
    )
    category: Literal[CATEGORIES] | None = Field(  # type: ignore[valid-type]
        default=None, description="Product category."
    )
    context: Annotated[Any, InjectedToolArg]

    @field_validator("keyword", mode="before")
    @classmethod
    def _blank_keyword_is_none(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip() or None
        return value

    @model_validator(mode="after")
    def _require_one_key(self):
        if not self.keyword and not self.category:
            raise ValueError("Provide a keyword or a category.")
        return self


@tool(args_schema=QueryProductArgs)
async def query_product(
    keyword: str | None = None, category: str | None = None, context: Any = None
) -> dict:
    """Search the product catalog by keyword, category, or both.

    Returns name, category, price, stock and description. Call this when the user asks what
    is available, about a product's price or stock, or wants recommendations.
    """
    max_results = context.max_results
    matches = search_products(keyword, category)[: max_results + 1]
    truncated = len(matches) > max_results
    result: dict = {
        "ok": True,
        "items": [
            {
                "product_id": p.product_id,
                "name": p.name,
                "category": p.category,
                "price": p.price,
                "stock": p.stock,
                "description": p.description,
            }
            for p in matches[:max_results]
        ],
        "truncated": truncated,
    }
    if truncated:
        result["hint"] = truncation_hint(max_results)
    return result
