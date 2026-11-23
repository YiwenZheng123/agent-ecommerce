"""Online retrieval pipeline: rewrite -> synonyms -> (dense | bm25 | hybrid) -> MySQL `done` rows -> rerank -> gate."""

import asyncio
from dataclasses import dataclass
from typing import Literal, get_args

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import KnowledgeChunk
from app.knowledge.confidence import Confidence, ConfidencePolicy, evidence_confidence, is_sufficient
from app.knowledge.embedder import Embedder
from app.knowledge.query import Rewriter, Synonyms, category_filter
from app.knowledge.reranker import Reranker
from app.knowledge.types import vector_text
from app.knowledge.vector_store import KnowledgeEmptyError, VectorStore

Strategy = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
STRATEGIES: tuple[Strategy, ...] = get_args(Strategy)


@dataclass(frozen=True)
class Evidence:
    chunk_id: int
    section_path: str | None
    question: str
    answer: str
    category: str
    content_type: str | None
    product_category: str
    retrieval_score: float
    rerank_score: float | None
    is_key_clause: bool = False


@dataclass(frozen=True)
class PipelineResult:
    raw_question: str
    standard_question: str
    bm25_query: str
    strategy: Strategy
    status: Literal["sufficient", "low_confidence"]
    items: list[Evidence]
    top_score: float | None
    queries: tuple[str, ...] = ()
    confidence: Confidence | None = None


class RetrievalPipeline:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        embedder: Embedder,
        store: VectorStore,
        reranker: Reranker,
        rewriter: Rewriter,
        synonyms: Synonyms,
        *,
        dense_top_k: int,
        sparse_top_k: int,
        rrf_k: int,
        fusion_top_k: int,
        rerank_top_k: int,
        min_rerank_score: float,
        policy: ConfidencePolicy | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._embedder = embedder
        self._store = store
        self._reranker = reranker
        self._rewriter = rewriter
        self._synonyms = synonyms
        self._dense_top_k = dense_top_k
        self._sparse_top_k = sparse_top_k
        self._rrf_k = rrf_k
        self._fusion_top_k = fusion_top_k
        self._rerank_top_k = rerank_top_k
        self._min_rerank_score = min_rerank_score
        self._policy = policy or ConfidencePolicy.legacy(min_rerank_score)

    @property
    def policy(self) -> ConfidencePolicy:
        return self._policy

    @property
    def min_rerank_score(self) -> float:
        return self._min_rerank_score

    async def _understand(
        self, question: str, rewrite: bool, product_category: str | None
    ) -> tuple[str, str, str | None]:
        expr = category_filter(product_category)  # raises ValueError on an unknown category
        standard = await self._rewriter(question) if rewrite else question
        return standard, self._synonyms.expand(standard), expr

    def _embed(self, text: str) -> list[float]:
        return self._embedder.encode([text])[0]

    def _dense(self, standard: str, expr: str | None, limit: int) -> list[tuple[int, float]]:
        return self._store.search_dense(self._embed(standard), limit, expr)

    def _hybrid(self, standard: str, bm25_query: str, expr: str | None, limit: int) -> list[tuple[int, float]]:
        return self._store.hybrid_search(
            self._embed(standard),
            bm25_query,
            dense_limit=self._dense_top_k,
            sparse_limit=self._sparse_top_k,
            limit=limit,
            rrf_k=self._rrf_k,
            expr=expr,
        )

    async def _done_rows(self, ids: list[int]) -> dict[int, KnowledgeChunk]:
        if not ids:
            return {}
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    select(KnowledgeChunk).where(
                        KnowledgeChunk.id.in_(ids), KnowledgeChunk.vectorize_status == "done"
                    )
                )
            ).scalars().all()
        return {row.id: row for row in rows}

    async def _rerank(self, standard: str, rows: list[KnowledgeChunk]) -> list[float]:
        if not rows:
            return []
        passages = [vector_text(r.category, r.questions, r.answer) for r in rows]
        return await asyncio.to_thread(self._reranker.score, standard, passages)

    async def run(
        self,
        question: str,
        *,
        product_category: str | None = None,
        strategy: Strategy = "hybrid_rerank",
        rewrite: bool = True,
        gate: bool = True,
    ) -> PipelineResult:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy: {strategy!r}")
        standard, bm25_query, expr = await self._understand(question, rewrite, product_category)

        # Embedding (GPU), Milvus and the reranker are synchronous: keep them off the event loop.
        if strategy == "dense":
            hits = await asyncio.to_thread(self._dense, standard, expr, self._fusion_top_k)
        elif strategy == "bm25":
            hits = await asyncio.to_thread(self._store.search_bm25, bm25_query, self._fusion_top_k, expr)
        elif strategy == "hybrid":
            hits = await asyncio.to_thread(self._hybrid, standard, bm25_query, expr, self._fusion_top_k)
        else:
            hits = await asyncio.to_thread(self._hybrid, standard, bm25_query, expr, self._fusion_top_k)
        return await self._finish(question, standard, bm25_query, hits, strategy, gate)

    async def run_many(
        self,
        standard_question: str,
        queries: list[str],
        *,
        product_category: str | None = None,
        strategy: Strategy = "hybrid_rerank",
    ) -> PipelineResult:
        """Retrieve for the standard question plus expanded queries, merge by chunk id (best retrieval score),
        then rerank the union once against `standard_question`. Never rewrites; the gate is the same as run()."""
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy: {strategy!r}")
        expr = category_filter(product_category)
        all_queries = (standard_question, *queries)

        def search(query: str) -> list[tuple[int, float]]:
            bm25_query = self._synonyms.expand(query)
            if strategy == "dense":
                return self._dense(query, expr, self._fusion_top_k)
            if strategy == "bm25":
                return self._store.search_bm25(bm25_query, self._fusion_top_k, expr)
            return self._hybrid(query, bm25_query, expr, self._fusion_top_k)

        per_query = await asyncio.gather(*(asyncio.to_thread(search, q) for q in all_queries))
        best: dict[int, float] = {}
        for hits in per_query:
            for chunk_id, score in hits:
                best[chunk_id] = max(best.get(chunk_id, float(score)), float(score))
        merged = sorted(best.items(), key=lambda t: t[1], reverse=True)
        return await self._finish(
            standard_question, standard_question, self._synonyms.expand(standard_question), merged, strategy, True,
            all_queries,
        )

    async def _finish(
        self,
        raw_question: str,
        standard: str,
        bm25_query: str,
        hits: list[tuple[int, float]],
        strategy: Strategy,
        gate: bool,
        queries: tuple[str, ...] = (),
    ) -> PipelineResult:
        """Shared tail of run() / run_many(): empty-collection check, `done` filter, rerank, top_k, gate."""
        if not hits and await asyncio.to_thread(self._store.count) == 0:
            # No candidates because there is nothing to search (collection missing or empty): an outage, which
            # must not reach the low-confidence pool. Checked only on an empty result, so it costs nothing normally.
            raise KnowledgeEmptyError("The knowledge collection is missing or empty; run `make kb-vectorize`.")

        by_id = await self._done_rows([chunk_id for chunk_id, _ in hits])
        # MySQL is the source of truth: ids it lacks as `done` are dropped; retrieval order is kept.
        kept = [(by_id[chunk_id], float(score)) for chunk_id, score in hits if chunk_id in by_id]

        rerank_scores: list[float | None]
        if strategy == "hybrid_rerank":
            scores = await self._rerank(standard, [row for row, _ in kept])
            order = sorted(range(len(kept)), key=lambda i: scores[i], reverse=True)
            kept = [kept[i] for i in order]
            rerank_scores = [scores[i] for i in order]
        else:
            rerank_scores = [None] * len(kept)
        kept, rerank_scores = kept[: self._rerank_top_k], rerank_scores[: self._rerank_top_k]

        items = [
            Evidence(
                chunk_id=row.id,
                section_path=row.section_path,
                question=row.questions.split("\n", 1)[0],
                answer=row.answer,
                category=row.category,
                content_type=row.content_type,
                product_category=row.product_category,
                retrieval_score=score,
                rerank_score=rerank,
                is_key_clause=bool(row.is_key_clause),
            )
            for (row, score), rerank in zip(kept, rerank_scores)
        ]
        top_score: float | None = None
        if items:
            top = items[0]
            top_score = top.rerank_score if strategy == "hybrid_rerank" else top.retrieval_score
        confidence: Confidence | None = None
        if strategy == "hybrid_rerank":
            confidence = evidence_confidence(
                [e.rerank_score for e in items if e.rerank_score is not None],
                items[0].is_key_clause if items else False,
                self._policy,
            )
        if not items:
            status = "low_confidence"
        elif confidence is not None and gate and not is_sufficient(confidence):
            status = "low_confidence"
        else:
            status = "sufficient"
        return PipelineResult(raw_question, standard, bm25_query, strategy, status, items, top_score, queries, confidence)


    async def route_scores(
        self, question: str, *, product_category: str | None = None, rewrite: bool = True
    ) -> dict[int, dict[str, float | None]]:
        """Per chunk: dense / bm25 / rrf / rerank score (None where that route did not return it). For /kb self-test."""
        standard, bm25_query, expr = await self._understand(question, rewrite, product_category)
        limit = self._fusion_top_k
        dense = await asyncio.to_thread(self._dense, standard, expr, limit)
        bm25 = await asyncio.to_thread(self._store.search_bm25, bm25_query, limit, expr)
        fused = await asyncio.to_thread(self._hybrid, standard, bm25_query, expr, limit)

        by_id = await self._done_rows(list({i for ranked in (dense, bm25, fused) for i, _ in ranked}))
        result: dict[int, dict[str, float | None]] = {
            i: {"dense": None, "bm25": None, "rrf": None, "rerank": None} for i in by_id
        }
        for key, ranked in (("dense", dense), ("bm25", bm25), ("rrf", fused)):
            for chunk_id, score in ranked:
                if chunk_id in result:
                    result[chunk_id][key] = float(score)
        fused_rows = [by_id[i] for i, _ in fused if i in by_id]
        for row, score in zip(fused_rows, await self._rerank(standard, fused_rows)):
            result[row.id]["rerank"] = float(score)
        return result
