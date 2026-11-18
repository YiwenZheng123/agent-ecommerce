"""Query understanding: synonym expansion (BM25 side), category filter expression, LLM rewriter."""

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from app.knowledge.types import PRODUCT_CATEGORIES
from app.prompts.expand import EXPAND_PROMPT
from app.prompts.rewrite import REWRITE_PROMPT

logger = logging.getLogger(__name__)

MAX_REWRITE_CHARS = 300
_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _same_word(a: str, b: str) -> bool:
    """Equal, or one is the other plus a plural "s" / "es" (no stemming)."""
    return a == b or a in (b + "s", b + "es") or b in (a + "s", a + "es")


def _contains(tokens: list[str], phrase: tuple[str, ...]) -> bool:
    n = len(phrase)
    return any(all(_same_word(t, w) for t, w in zip(tokens[i : i + n], phrase)) for i in range(len(tokens) - n + 1))


class Synonyms:
    def __init__(self, groups: list[list[str]]):
        self._groups = [[(variant, tuple(_tokens(variant))) for variant in group] for group in groups]

    @classmethod
    def load(cls, path: str | Path) -> "Synonyms":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            return cls([list(group) for group in data["groups"]])
        except FileNotFoundError:
            logger.warning("synonym file %s not found; synonym expansion is disabled", path)
            return cls([])

    def expand(self, text: str) -> str:
        tokens = _tokens(text)
        extra: list[str] = []
        for group in self._groups:
            hit = {variant for variant, phrase in group if phrase and _contains(tokens, phrase)}
            if not hit:
                continue
            extra.extend(v for v, _ in group if v not in hit and v not in extra)
        return f"{text} {' '.join(extra)}" if extra else text


def category_filter(product_category: str | None) -> str | None:
    """Milvus filter expression; only whitelisted category names are ever interpolated."""
    if product_category is None:
        return None
    if product_category not in PRODUCT_CATEGORIES:
        raise ValueError(f"unknown product category: {product_category!r}")
    if product_category == "general":
        return 'product_category in ["general"]'
    return f'product_category in ["{product_category}", "general"]'


class RewriteResult(BaseModel):
    standard_question: str


Rewriter = Callable[[str], Awaitable[str]]


def build_rewriter(model: BaseChatModel, method: str, *, timeout: float) -> Rewriter:
    """`timeout` (seconds) bounds the LLM call; a timeout falls back to the original question like any failure."""
    chain = REWRITE_PROMPT | model.with_structured_output(RewriteResult, method=method)

    async def rewrite(question: str) -> str:
        try:
            result = await asyncio.wait_for(chain.ainvoke({"question": question}), timeout=timeout)
            if not isinstance(result, RewriteResult):
                raise TypeError(f"rewrite returned {type(result).__name__}, expected RewriteResult")
        except Exception:
            logger.warning("query rewrite failed; using the original question", exc_info=True)
            return question
        standard = result.standard_question.strip()
        if not standard or len(standard) > MAX_REWRITE_CHARS:
            logger.warning("query rewrite returned an unusable result (%d chars); using the original", len(standard))
            return question
        return standard

    return rewrite


class ExpandResult(BaseModel):
    queries: list[str]


Expander = Callable[[str, list[str]], Awaitable[list[str]]]


def build_expander(model: BaseChatModel, method: str, *, timeout: float, count: int) -> Expander:
    """Expand a standard question into up to `count` differently-angled queries. Any failure (error, timeout,
    wrong type, nothing usable) returns [] so the caller falls back to the standard question alone."""
    chain = EXPAND_PROMPT | model.with_structured_output(ExpandResult, method=method)

    async def expand(standard_question: str, entity_hints: list[str]) -> list[str]:
        try:
            result = await asyncio.wait_for(
                chain.ainvoke(
                    {"question": standard_question, "entities": ", ".join(entity_hints) or "none", "count": count}
                ),
                timeout=timeout,
            )
            if not isinstance(result, ExpandResult):
                raise TypeError(f"expand returned {type(result).__name__}, expected ExpandResult")
        except Exception as exc:
            # Type name only: a traceback or message can carry model output derived from the user's text.
            logger.warning("query expansion failed; using the standard question only expand_error=%s", type(exc).__name__)
            return []
        seen = {standard_question.strip().lower()}
        queries: list[str] = []
        for raw in result.queries:
            query = raw.strip()
            if query and query.lower() not in seen:
                seen.add(query.lower())
                queries.append(query)
        if not queries:
            logger.warning("query expansion returned no usable queries")
        return queries[:count]

    return expand
