"""Default tool registry."""

from app.core.config import Settings
from app.tools.definitions.faq import query_faq
from app.tools.definitions.logistics import query_logistics
from app.tools.definitions.order import query_order
from app.tools.definitions.product import query_product
from app.tools.definitions.ticket import create_ticket
from app.tools.registry import ToolRegistry

TOOL_NAMES = ("query_order", "query_logistics", "query_product", "query_faq", "create_ticket")


def build_registry(settings: Settings) -> ToolRegistry:
    registry = ToolRegistry(
        timeout_seconds=settings.tool_timeout_seconds, max_retries=settings.tool_max_retries
    )
    for tool in (query_order, query_logistics, query_product, query_faq, create_ticket):
        # Rewrite LLM + retrieval + rerank outlast the generic limit.
        timeout = settings.kb_tool_timeout_seconds if tool is query_faq else None
        registry.register(tool, timeout=timeout)
    return registry
