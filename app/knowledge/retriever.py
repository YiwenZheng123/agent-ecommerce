"""Online retrieval: query -> BGE-M3 vector -> Milvus top-k -> `done` rows from MySQL."""

import asyncio
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import KnowledgeChunk
from app.knowledge.embedder import Embedder
from app.knowledge.vector_store import VectorStore


@dataclass(frozen=True)
class RetrievedChunk:
    id: int
    category: str
    questions: str
    answer: str
    section_path: str | None
    content_type: str | None
    is_key_clause: bool
    score: float


class KnowledgeRetriever:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        embedder: Embedder,
        store: VectorStore,
        *,
        top_k: int,
        min_score: float,
    ) -> None:
        self._session_factory = session_factory
        self._embedder = embedder
        self._store = store
        self._top_k = top_k
        self._min_score = min_score

    @property
    def top_k(self) -> int:
        return self._top_k

    def _embed_and_search(self, query: str, limit: int) -> list[tuple[int, float]]:
        vector = self._embedder.encode([query])[0]
        return self._store.search_dense(vector, limit)

    async def search(
        self, query: str, *, top_k: int | None = None, min_score: float | None = None
    ) -> list[RetrievedChunk]:
        limit = self._top_k if top_k is None else top_k
        threshold = self._min_score if min_score is None else min_score
        # Embedding (GPU) and the Milvus call are synchronous: keep them off the event loop.
        hits = await asyncio.to_thread(self._embed_and_search, query, limit)
        hits = [(chunk_id, score) for chunk_id, score in hits if score >= threshold]
        if not hits:
            return []
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    select(KnowledgeChunk).where(
                        KnowledgeChunk.id.in_([chunk_id for chunk_id, _ in hits]),
                        KnowledgeChunk.vectorize_status == "done",
                    )
                )
            ).scalars().all()
        by_id = {row.id: row for row in rows}
        # MySQL is the source of truth: ids it does not have as `done` are dropped; score order is kept.
        return [
            RetrievedChunk(
                id=row.id,
                category=row.category,
                questions=row.questions,
                answer=row.answer,
                section_path=row.section_path,
                content_type=row.content_type,
                is_key_clause=bool(row.is_key_clause),
                score=float(score),
            )
            for chunk_id, score in hits
            if (row := by_id.get(chunk_id)) is not None
        ]
