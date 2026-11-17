import asyncio
import logging

from fastapi import APIRouter

from app.api.deps import get_reranker, get_vector_store
from app.knowledge.vector_store import VectorStore

router = APIRouter()
logger = logging.getLogger(__name__)


EMPTY_WARNING = (
    "The knowledge base is empty (no vectors in Milvus): query_faq will find nothing. "
    "Run `make kb-init-db`, `make kb-build` and `make kb-vectorize`."
)


async def _knowledge_status() -> str:
    """not_loaded (store or reranker never created in this process), unavailable, empty (reachable, 0 vectors) or ok.

    With KB_PRELOAD=true a reranker that fails to load fails startup, so a running server never reports
    "ok" with a broken reranker.
    """
    if get_vector_store.cache_info().currsize == 0 or get_reranker.cache_info().currsize == 0:
        return "not_loaded"
    try:
        # Sync Milvus call (bounded by the store's timeout): keep it off the event loop.
        count = await asyncio.to_thread(get_vector_store().count)
    except Exception as exc:  # KnowledgeUnavailableError / KnowledgeSchemaError in practice; never fail /health
        logger.warning("Knowledge store unavailable: %s", type(exc).__name__)
        return "unavailable"
    return "ok" if count else "empty"


async def warn_if_knowledge_empty(store: VectorStore) -> None:
    """Startup check: log a warning when the store is reachable but holds no vectors. Never raises."""
    try:
        count = await asyncio.to_thread(store.count)
    except Exception:  # unreachable: /health and query_faq already report that
        return
    if count == 0:
        logger.warning(EMPTY_WARNING)


@router.get("/health")
async def health() -> dict[str, str]:
    # `status` is always "ok": the chat page uses it to show the service as online.
    return {"status": "ok", "knowledge": await _knowledge_status()}
