"""Knowledge-base admin API behind the /kb page. Long tasks run synchronously and return a `log`
of summary lines produced by the same functions as the CLI output."""

import asyncio
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.exc import InterfaceError, OperationalError, ProgrammingError

from app.api.deps import get_knowledge_service
from app.knowledge import summary
from app.knowledge.citations import edge_order
from app.knowledge.pipeline import Strategy
from app.knowledge.reranker import RerankerUnavailableError
from app.knowledge.service import KbBusyError, KnowledgeService, MaterialError
from app.knowledge.types import ChunkDraft, ProductCategory
from app.knowledge.vector_store import KnowledgeEmptyError, KnowledgeSchemaError, KnowledgeUnavailableError
from app.knowledge.vectorize import VectorizeResult

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/kb")

Service = Annotated[KnowledgeService, Depends(get_knowledge_service)]
ContentType = Literal["faq", "policy", "manual", "spec"]

BUSY_DETAIL = "Another knowledge-base job is running."
UNAVAILABLE_DETAIL = "Milvus is not reachable."
MYSQL_DETAIL = "MySQL is not reachable."
LLM_DETAIL = "The language model request failed."
RERANKER_DETAIL = "The reranker is not available."
CHUNK_NOT_FOUND = "Chunk not found."
NO_TABLES_DETAIL = "Knowledge tables are missing — run `make kb-init-db`."
# The infrastructure errors `_errors()` maps; anything else escaping mining is treated as an LLM failure.
_MAPPED = (
    KbBusyError,
    KnowledgeUnavailableError,
    MaterialError,
    OperationalError,
    InterfaceError,
    ProgrammingError,
    RerankerUnavailableError,
)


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
    strategy: Strategy = "hybrid_rerank"
    product_category: ProductCategory | None = None
    rewrite: bool = True


class RebuildRequest(BaseModel):
    confirm: Literal["REBUILD"]


@contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except KbBusyError:
        raise HTTPException(409, BUSY_DETAIL) from None
    except MaterialError as exc:
        raise HTTPException(422, str(exc)) from None
    except (KnowledgeSchemaError, KnowledgeEmptyError) as exc:
        logger.warning("Knowledge store not usable: %s", exc)
        raise HTTPException(503, str(exc)) from None
    except KnowledgeUnavailableError as exc:
        logger.warning("Knowledge store unavailable: %s", exc)
        raise HTTPException(503, UNAVAILABLE_DETAIL) from None
    except RerankerUnavailableError as exc:
        logger.warning("Reranker unavailable: %s", exc)
        raise HTTPException(503, RERANKER_DETAIL) from None
    except (OperationalError, InterfaceError):
        logger.exception("MySQL unavailable during a knowledge-base request")
        raise HTTPException(503, MYSQL_DETAIL) from None
    except ProgrammingError:
        # MySQL 1146 in practice: a chapter 2 database upgraded without `make kb-init-db`.
        logger.exception("Knowledge tables missing during a knowledge-base request")
        raise HTTPException(503, NO_TABLES_DETAIL) from None


def _chunk(d: ChunkDraft) -> dict:
    return {**asdict(d), "is_table": d.answer.lstrip().startswith("|")}


async def _vectorize_after(service: KnowledgeService) -> tuple[VectorizeResult | None, str | None]:
    """Follow-up vectorize after a write that already succeeded: a failure becomes a note, not an error."""
    try:
        return await service.vectorize(), None
    except KnowledgeSchemaError as exc:
        logger.warning("Follow-up vectorize skipped, schema outdated: %s", exc)
        return None, str(exc)
    except KnowledgeUnavailableError as exc:
        logger.warning("Follow-up vectorize skipped, store unavailable: %s", exc)
        return None, "Milvus is not reachable; run Vectorize pending once it is back."
    except KbBusyError:
        return None, "another knowledge-base job is running; run Vectorize pending when it has finished."


@router.get("/status")
async def status(service: Service) -> dict:
    with _errors():
        kb = await service.status()
        mining = await service.mining_status()
    return {**asdict(kb), "mining_status": mining}


@router.get("/materials")
async def materials(service: Service) -> list[dict]:
    with _errors():
        infos = await asyncio.to_thread(service.list_materials)
    return [asdict(m) for m in infos]


@router.get("/materials/preview")
async def material_preview(service: Service, path: Annotated[str, Query(min_length=1)]) -> list[dict]:
    # Only exact top-level material names are accepted: no traversal, no manual entries.
    if path not in await asyncio.to_thread(service.material_paths):
        raise HTTPException(404, "Unknown knowledge material.")
    with _errors():
        drafts = await asyncio.to_thread(service.preview_file, path)
    return [_chunk(d) for d in drafts]


@router.post("/build")
async def build(service: Service) -> dict:
    with _errors():
        r = await service.build_docs()
    return {"inserted": r.inserted, "duplicates": r.duplicates, "stale": r.stale, "log": summary.build_lines(r)}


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
        # Vectorize as a separate step: once the rows are saved, a Milvus outage must not turn into an error
        # (the chunks stay pending, and a retry would only report them as duplicates).
        r = await service.add_manual(request.text, request.content_type, vectorize=False)
    log = summary.manual_lines(r)
    vectorized = False
    if request.vectorize and r.inserted:
        with _errors():  # MySQL errors still map to 503
            result, note = await _vectorize_after(service)
        if result is not None:
            vectorized = True
            log += summary.vectorize_lines(result)
        else:
            log.append(f"Saved {r.inserted} chunk(s) as pending — {note}")
    return {
        "inserted": r.inserted,
        "duplicates": r.duplicates,
        "chunk_ids": r.chunk_ids,
        "vectorized": vectorized,
        "log": log,
    }


@router.post("/seed-history")
async def seed_history(service: Service) -> dict:
    with _errors():
        inserted = await service.seed_history()
    return {"inserted": inserted, "log": summary.seed_history_lines(inserted)}


@router.post("/mine")
async def mine(service: Service) -> dict:
    with _errors():
        try:
            extracted, deduped = await service.mine()
        except _MAPPED:
            raise
        except Exception as exc:
            logger.exception("Conversation mining failed")
            raise HTTPException(502, LLM_DETAIL) from exc
    log = summary.mine_lines(extracted, deduped)
    with _errors():  # MySQL errors still map to 503
        vectorized, note = await _vectorize_after(service)
    log += summary.vectorize_lines(vectorized) if vectorized else [f"vectorize: skipped — {note}"]
    return {
        "extract": asdict(extracted),
        "dedupe": asdict(deduped),
        "vectorize": asdict(vectorized) if vectorized else None,
        "log": log,
    }


@router.get("/staging")
async def staging(service: Service, limit: Annotated[int, Query(ge=1, le=1000)] = 200) -> list[dict]:
    with _errors():
        return await service.staging_rows(limit)


@router.post("/search")
async def search(service: Service, request: SearchRequest) -> dict:
    """Self-test view: every hit of the chosen strategy with each route's score; `status` is the gate's verdict."""
    with _errors():
        result, scores = await service.search(
            request.query,
            strategy=request.strategy,
            product_category=request.product_category,
            rewrite=request.rewrite,
        )
    # `n` is the evidence number query_faq would give; a low-confidence lookup shows the model no evidence.
    numbers = (
        {e.chunk_id: n for n, e in enumerate(edge_order(result.items), start=1)}
        if result.status == "sufficient"
        else {}
    )
    empty = {"dense": None, "bm25": None, "rrf": None, "rerank": None}
    items = []
    for e in result.items[: request.top_k]:
        item = {
            "chunk_id": e.chunk_id,
            "section_path": e.section_path,
            "question": e.question,
            "answer": e.answer,
            "product_category": e.product_category,
            "scores": scores.get(e.chunk_id, empty),
        }
        if e.chunk_id in numbers:
            item = {"n": numbers[e.chunk_id], **item}
        items.append(item)
    return {
        "standard_question": result.standard_question,
        "bm25_query": result.bm25_query,
        "status": result.status,
        "top_score": result.top_score,
        "items": items,
    }


@router.get("/chunks/{chunk_id}")
async def chunk(service: Service, chunk_id: int) -> dict:
    """The source text behind a citation. Only `done` chunks are served."""
    with _errors():
        row = await service.get_chunk(chunk_id)
    if row is None:
        raise HTTPException(404, CHUNK_NOT_FOUND)
    return {
        "id": row.id,
        "section_path": row.section_path,
        "questions": row.questions,
        "answer": row.answer,
        "content_type": row.content_type,
        "product_category": row.product_category,
        "prev_chunk_id": row.prev_chunk_id,
        "next_chunk_id": row.next_chunk_id,
    }


@router.post("/rebuild")
async def rebuild(service: Service, request: RebuildRequest) -> dict:
    with _errors():
        result = await service.rebuild()
    return {**result, "log": summary.rebuild_lines(result)}
