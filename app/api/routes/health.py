import asyncio
import logging

from fastapi import APIRouter

from app.api.deps import get_vector_store

router = APIRouter()
logger = logging.getLogger(__name__)


async def _knowledge_status() -> str:
    if get_vector_store.cache_info().currsize == 0:
        return "not_loaded"
    try:
        # Sync Milvus call (bounded by the store's timeout): keep it off the event loop.
        await asyncio.to_thread(get_vector_store().count)
    except Exception as exc:  # KnowledgeUnavailableError in practice; /health must never fail
        logger.warning("Knowledge store unavailable: %s", type(exc).__name__)
        return "unavailable"
    return "ok"


@router.get("/health")
async def health() -> dict[str, str]:
    # `status` is always "ok": the chat page uses it to show the service as online.
    return {"status": "ok", "knowledge": await _knowledge_status()}
