"""Shared knowledge-base types and pure helpers."""

import hashlib
import re
from dataclasses import dataclass
from typing import Literal

CATEGORIES: tuple[str, ...] = (
    "returns",
    "refunds",
    "exchanges",
    "delivery",
    "payment",
    "orders",
    "warranty",
    "invoice",
    "gift cards",
    "membership",
    "products",
    "other",
)

PRODUCT_CATEGORIES: tuple[str, ...] = (
    "electronics",
    "apparel",
    "home",
    "beauty",
    "sports",
    "books",
    "general",
)

# What the model may pass as query_faq's product_category. "general" is deliberately absent: the model never asks
# for it, the pipeline adds it to every filter.
ProductCategory = Literal["electronics", "apparel", "home", "beauty", "sports", "books"]


@dataclass(frozen=True)
class ChunkDraft:
    category: str
    questions: str
    answer: str
    section_path: str | None
    content_type: str
    is_key_clause: bool
    group_key: str
    product_category: str = "general"


def vector_text(category: str, questions: str, answer: str) -> str:
    return f"{category}\n{questions}\n{answer}"


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def fingerprint(questions: str, answer: str) -> str:
    payload = _normalize(questions) + "\n" + _normalize(answer)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Time-limit, money and obligation wording. Applied to every chunk alike.
KEY_CLAUSE_PATTERNS: tuple[re.Pattern, ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bwithin\s+\d+\s+(?:(?:business|working|calendar)\s+)?(?:days?|hours?|weeks?|months?)\b",
        r"\b\d+\s+(?:(?:business|working|calendar)\s+)?days?\b",
        r"\bbusiness\s+days?\b",
        r"\bdeadline\b",
        r"\bnot\s+covered\b",
        r"\bnon-?refundable\b",
        r"\bmust\b",
        r"\$\s?\d",
        r"\b\d+(?:\.\d+)?\s*(?:USD|dollars?|EUR|GBP)\b",
    )
)


def is_key_clause(text: str) -> bool:
    return any(p.search(text) for p in KEY_CLAUSE_PATTERNS)
