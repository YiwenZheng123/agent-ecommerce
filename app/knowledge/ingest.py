"""Idempotent chunk ingestion into MySQL knowledge_chunks."""

from collections import defaultdict
from dataclasses import dataclass

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import KnowledgeChunk
from app.knowledge.types import ChunkDraft, fingerprint


@dataclass
class IngestResult:
    inserted: int
    duplicates: int
    chunk_ids: list[int]
    # Build only: document chunks already in knowledge_chunks that match no current material / manual entry
    # (an edited or removed source). Build only adds; Rebuild everything removes them.
    stale: int = 0


async def existing_fingerprints(session: AsyncSession) -> set[str]:
    rows = await session.execute(select(KnowledgeChunk.questions, KnowledgeChunk.answer))
    return {fingerprint(q, a) for q, a in rows.all()}


async def link_pointers(session: AsyncSession, groups: list[list[int]]) -> None:
    """Back-fill prev/next chunk ids within each group, in list order."""
    for ids in groups:
        for i, chunk_id in enumerate(ids):
            await session.execute(
                update(KnowledgeChunk)
                .where(KnowledgeChunk.id == chunk_id)
                .values(
                    prev_chunk_id=ids[i - 1] if i > 0 else None,
                    next_chunk_id=ids[i + 1] if i < len(ids) - 1 else None,
                )
            )


async def ingest_drafts_in_session(session: AsyncSession, drafts: list[ChunkDraft]) -> IngestResult:
    seen = await existing_fingerprints(session)
    fresh: list[ChunkDraft] = []
    duplicates = 0
    for d in drafts:
        fp = fingerprint(d.questions, d.answer)
        if fp in seen:
            duplicates += 1
            continue
        seen.add(fp)
        fresh.append(d)

    rows = [
        KnowledgeChunk(
            category=d.category,
            questions=d.questions,
            answer=d.answer,
            section_path=d.section_path,
            content_type=d.content_type,
            is_key_clause=d.is_key_clause,
            product_category=d.product_category,
            vectorize_status="pending",
        )
        for d in fresh
    ]
    session.add_all(rows)
    await session.flush()

    groups: dict[str, list[int]] = defaultdict(list)
    for d, row in zip(fresh, rows):
        groups[d.group_key].append(row.id)
    await link_pointers(session, list(groups.values()))
    return IngestResult(inserted=len(rows), duplicates=duplicates, chunk_ids=[r.id for r in rows])


async def ingest_drafts(session_factory, drafts: list[ChunkDraft]) -> IngestResult:
    async with session_factory() as session:
        async with session.begin():
            return await ingest_drafts_in_session(session, drafts)
