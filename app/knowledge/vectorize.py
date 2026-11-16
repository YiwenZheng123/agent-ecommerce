"""Resumable vectorization (MySQL pending -> Milvus -> done) and dual-write status."""

import asyncio
from dataclasses import dataclass

from sqlalchemy import String, case, cast, func, select, update

from app.db.models import KnowledgeChunk
from app.knowledge.embedder import Embedder
from app.knowledge.types import vector_text
from app.knowledge.vector_store import KnowledgeSchemaError, KnowledgeUnavailableError, VectorRow, VectorStore


@dataclass
class VectorizeResult:
    processed: int
    remaining: int


@dataclass
class KbStatus:
    total: int
    pending: int
    done: int
    key_clauses: int
    milvus_count: int | None
    consistent: bool


async def _mark_done(session_factory, ids: list[int]) -> None:
    async with session_factory() as session, session.begin():
        await session.execute(
            update(KnowledgeChunk)
            .where(KnowledgeChunk.id.in_(ids))
            .values(vector_id=cast(KnowledgeChunk.id, String(64)), vectorize_status="done")
        )


async def _count_pending(session_factory) -> int:
    async with session_factory() as session:
        return (
            await session.execute(
                select(func.count())
                .select_from(KnowledgeChunk)
                .where(KnowledgeChunk.vectorize_status == "pending")
            )
        ).scalar_one()


async def vectorize_pending(
    session_factory,
    embedder: Embedder,
    store: VectorStore,
    *,
    batch_size: int = 32,
    limit: int | None = None,
) -> VectorizeResult:
    await asyncio.to_thread(store.ensure_collection)
    processed = 0
    while limit is None or processed < limit:
        take = batch_size if limit is None else min(batch_size, limit - processed)
        async with session_factory() as session:
            rows = (
                await session.execute(
                    select(
                        KnowledgeChunk.id,
                        KnowledgeChunk.category,
                        KnowledgeChunk.questions,
                        KnowledgeChunk.answer,
                        KnowledgeChunk.product_category,
                        KnowledgeChunk.content_type,
                    )
                    .where(KnowledgeChunk.vectorize_status == "pending")
                    .order_by(KnowledgeChunk.id)
                    .limit(take)
                )
            ).all()
        if not rows:
            break
        ids = [r.id for r in rows]
        texts = [vector_text(r.category, r.questions, r.answer) for r in rows]
        vectors = await asyncio.to_thread(embedder.encode, texts)
        # Milvus VARCHAR fields are non-nullable here: a NULL content_type is stored as "".
        vector_rows = [
            VectorRow(r.id, v, t, r.product_category, r.content_type or "")
            for r, v, t in zip(rows, vectors, texts, strict=True)
        ]
        await asyncio.to_thread(store.upsert, vector_rows)
        await _mark_done(session_factory, ids)
        processed += len(ids)
    return VectorizeResult(processed=processed, remaining=await _count_pending(session_factory))


async def kb_status(session_factory, store: VectorStore) -> KbStatus:
    async with session_factory() as session:
        row = (
            await session.execute(
                select(
                    func.count(),
                    func.coalesce(func.sum(case((KnowledgeChunk.vectorize_status == "pending", 1), else_=0)), 0),
                    func.coalesce(func.sum(case((KnowledgeChunk.vectorize_status == "done", 1), else_=0)), 0),
                    func.coalesce(func.sum(case((KnowledgeChunk.is_key_clause.is_(True), 1), else_=0)), 0),
                )
            )
        ).one()
    total, pending, done, key_clauses = (int(x) for x in row)
    try:
        milvus_count: int | None = await asyncio.to_thread(store.count)
    except KnowledgeSchemaError:
        raise  # an outdated collection is not 'unreachable': callers must surface the kb-rebuild hint
    except KnowledgeUnavailableError:
        milvus_count = None
    consistent = milvus_count is not None and pending == 0 and done == milvus_count
    return KbStatus(total, pending, done, key_clauses, milvus_count, consistent)
