"""Knowledge-base admin API behind the /kb page. Long tasks run synchronously and return a `log`
of summary lines produced by the same functions as the CLI output."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.exc import InterfaceError, OperationalError

from app.api.deps import get_knowledge_service
from app.knowledge import summary
from app.knowledge.service import KbBusyError, KnowledgeService
from app.knowledge.types import ChunkDraft
from app.knowledge.vector_store import KnowledgeUnavailableError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/kb")

Service = Annotated[KnowledgeService, Depends(get_knowledge_service)]
ContentType = Literal["faq", "policy", "manual", "spec"]

BUSY_DETAIL = "Another knowledge-base job is running."
UNAVAILABLE_DETAIL = "Milvus is not reachable."
MYSQL_DETAIL = "MySQL is not reachable."


class VectorizeRequest(BaseModel):
    limit: int | None = Field(default=None, ge=1)


class PreviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=50_000)
    content_type: ContentType


class ManualRequest(PreviewRequest):
    vectorize: bool = False


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=200)
    top_k: int = Field(default=5, ge=1, le=20)


class RebuildRequest(BaseModel):
    confirm: Literal["REBUILD"]


@contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except KbBusyError:
        raise HTTPException(409, BUSY_DETAIL) from None
    except KnowledgeUnavailableError as exc:
        logger.warning("Knowledge store unavailable: %s", exc)
        raise HTTPException(503, UNAVAILABLE_DETAIL) from None
    except (OperationalError, InterfaceError):
        logger.exception("MySQL unavailable during a knowledge-base request")
        raise HTTPException(503, MYSQL_DETAIL) from None


def _chunk(d: ChunkDraft) -> dict:
    return {**asdict(d), "is_table": d.answer.lstrip().startswith("|")}


@router.get("/status")
async def status(service: Service) -> dict:
    with _errors():
        kb = await service.status()
        mining = await service.mining_status()
    return {**asdict(kb), "mining_status": mining}


@router.get("/materials")
async def materials(service: Service) -> list[dict]:
    return [asdict(m) for m in service.list_materials()]


@router.get("/materials/preview")
async def material_preview(service: Service, path: Annotated[str, Query(min_length=1)]) -> list[dict]:
    if path not in {m.path for m in service.list_materials()}:
        raise HTTPException(404, "Unknown knowledge material.")
    return [_chunk(d) for d in service.preview_file(path)]


@router.post("/build")
async def build(service: Service) -> dict:
    with _errors():
        r = await service.build_docs()
    return {"inserted": r.inserted, "duplicates": r.duplicates, "log": summary.build_lines(r)}


@router.post("/vectorize")
async def vectorize(service: Service, request: VectorizeRequest | None = None) -> dict:
    with _errors():
        r = await service.vectorize(request.limit if request else None)
    return {"processed": r.processed, "remaining": r.remaining, "log": summary.vectorize_lines(r)}


@router.post("/preview")
async def preview(service: Service, request: PreviewRequest) -> list[dict]:
    with _errors():
        rows = await service.preview_text(request.text, request.content_type)
    return [{**_chunk(d), "duplicate": dup} for d, dup in rows]


@router.post("/manual")
async def manual(service: Service, request: ManualRequest) -> dict:
    with _errors():
        r = await service.add_manual(request.text, request.content_type, vectorize=request.vectorize)
        log = summary.manual_lines(r)
        if request.vectorize and r.inserted:
            log += summary.status_lines(await service.status())
    return {"inserted": r.inserted, "duplicates": r.duplicates, "chunk_ids": r.chunk_ids, "log": log}


@router.post("/seed-history")
async def seed_history(service: Service) -> dict:
    with _errors():
        inserted = await service.seed_history()
    return {"inserted": inserted, "log": summary.seed_history_lines(inserted)}


@router.post("/mine")
async def mine(service: Service) -> dict:
    with _errors():
        extracted, deduped = await service.mine()
        vectorized = await service.vectorize()
    return {
        "extract": asdict(extracted),
        "dedupe": asdict(deduped),
        "vectorize": asdict(vectorized),
        "log": summary.mine_lines(extracted, deduped) + summary.vectorize_lines(vectorized),
    }


@router.get("/staging")
async def staging(service: Service, limit: Annotated[int, Query(ge=1, le=1000)] = 200) -> list[dict]:
    with _errors():
        return await service.staging_rows(limit)


@router.post("/search")
async def search(service: Service, request: SearchRequest) -> list[dict]:
    with _errors():
        hits = await service.search(request.query, request.top_k)
    return [asdict(h) for h in hits]


@router.post("/rebuild")
async def rebuild(service: Service, request: RebuildRequest) -> dict:
    with _errors():
        result = await service.rebuild()
    return {**result, "log": summary.rebuild_lines(result)}
