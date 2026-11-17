"""KnowledgeService: one facade over the knowledge base, shared by the CLI and the /api/kb endpoints."""

import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import case, delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.models import KnowledgeChunk, QaExtractionStaging, QaMinedConversation
from app.knowledge import mining
from app.knowledge.chunker import chunk_markdown
from app.knowledge.embedder import Embedder
from app.knowledge.ingest import IngestResult, existing_fingerprints, ingest_drafts, ingest_drafts_in_session
from app.knowledge.materials import CONTENT_TYPES, read_material
from app.knowledge.mining import DedupeResult, ExtractResult, Extractor
from app.knowledge.pipeline import PipelineResult, RetrievalPipeline, Strategy
from app.knowledge.types import ChunkDraft, fingerprint
from app.knowledge.vector_store import VectorStore
from app.knowledge.vectorize import KbStatus, VectorizeResult, kb_status, vectorize_pending

MANUAL_DIR = "manual"
HISTORY_SEED = "history_seed.sql"


@dataclass
class MaterialInfo:
    path: str
    content_type: str
    chars: int
    lines: int
    chunks: int
    key_clauses: int
    table_split: bool


class KbBusyError(Exception):
    """Another long knowledge-base task is running in this process."""


class MaterialError(ValueError):
    """A material file cannot be read or chunked (missing/unknown type header, not UTF-8, ...)."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"Material {path} is invalid: {reason}")
        self.path = path
        self.reason = reason


def _is_table(answer: str) -> bool:
    return answer.lstrip().startswith("|")


def _table_split(drafts: list[ChunkDraft]) -> bool:
    """True when some section's table was split into several row chunks."""
    per_group: dict[str, int] = defaultdict(int)
    for d in drafts:
        if _is_table(d.answer):
            per_group[d.group_key] += 1
    return any(n > 1 for n in per_group.values())


class KnowledgeService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        embedder: Embedder,
        store: VectorStore,
        settings: Settings,
        *,
        extractor: Extractor | None,
        pipeline: RetrievalPipeline | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._embedder = embedder
        self._store = store
        self._settings = settings
        self._extractor = extractor
        self._pipeline = pipeline  # None: no retrieval self-test (CLI, evals)
        self._docs_dir = Path(settings.kb_docs_dir)
        self._lock = asyncio.Lock()

    # --- lock ------------------------------------------------------------

    @asynccontextmanager
    async def _exclusive(self):
        # No await between the check and the acquire, so an unlocked lock is taken without yielding.
        if self._lock.locked():
            raise KbBusyError("Another knowledge-base task is running. Try again when it has finished.")
        async with self._lock:
            yield

    # --- materials -------------------------------------------------------

    def _chunk(self, body: str, content_type: str, source: str, product_category: str = "general") -> list[ChunkDraft]:
        return chunk_markdown(
            body,
            content_type,
            source=source,
            product_category=product_category,
            max_chars=self._settings.kb_chunk_max_chars,
            overlap_chars=self._settings.kb_chunk_overlap_chars,
        )

    def _material_paths(self) -> list[Path]:
        return sorted(p for p in self._docs_dir.glob("*.md") if p.is_file())

    def _manual_paths(self) -> list[Path]:
        return sorted(p for p in (self._docs_dir / MANUAL_DIR).glob("*.md") if p.is_file())

    def _relative(self, path: Path) -> str:
        return path.relative_to(self._docs_dir).as_posix()

    def _drafts_for(self, path: Path, source: str | None = None) -> list[ChunkDraft]:
        rel = self._relative(path)
        try:
            material = read_material(path)
            return self._chunk(material.body, material.content_type, source or rel, material.product_category)
        except UnicodeDecodeError:
            raise MaterialError(rel, "not valid UTF-8 text") from None
        except ValueError as exc:
            raise MaterialError(rel, str(exc).removeprefix(f"{path}: ")) from exc

    def material_paths(self) -> list[str]:
        """The top-level material files (relative paths), without reading or chunking them."""
        return [self._relative(p) for p in self._material_paths()]

    def _resolve(self, rel: str) -> Path:
        root = self._docs_dir.resolve()
        path = (root / rel).resolve()
        if path.suffix != ".md" or not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"not a knowledge material: {rel}")
        return path

    def list_materials(self) -> list[MaterialInfo]:
        infos = []
        for path in self._material_paths():
            drafts = self._drafts_for(path)  # validates the file first (MaterialError)
            text = path.read_text(encoding="utf-8-sig")
            infos.append(
                MaterialInfo(
                    path=self._relative(path),
                    content_type=drafts[0].content_type if drafts else read_material(path).content_type,
                    chars=len(text),
                    lines=len(text.splitlines()),
                    chunks=len(drafts),
                    key_clauses=sum(d.is_key_clause for d in drafts),
                    table_split=_table_split(drafts),
                )
            )
        return infos

    def preview_file(self, path: str) -> list[ChunkDraft]:
        return self._drafts_for(self._resolve(path), source=path)

    async def preview_text(self, text: str, content_type: str) -> list[tuple[ChunkDraft, bool]]:
        self._check_type(content_type)
        # Chunking is CPU work: keep it off the event loop.
        drafts = await asyncio.to_thread(self._chunk, text, content_type, "preview")
        async with self._session_factory() as session:
            seen = await existing_fingerprints(session)
        return [(d, fingerprint(d.questions, d.answer) in seen) for d in drafts]

    @staticmethod
    def _check_type(content_type: str) -> None:
        if content_type not in CONTENT_TYPES:
            raise ValueError(f"content_type must be one of {', '.join(CONTENT_TYPES)}")

    # --- build / manual --------------------------------------------------

    def _all_drafts(self) -> list[ChunkDraft]:
        drafts: list[ChunkDraft] = []
        for path in [*self._material_paths(), *self._manual_paths()]:
            drafts.extend(self._drafts_for(path))
        return drafts

    async def _build_docs(self) -> IngestResult:
        # File reads and chunking are blocking: keep them off the event loop.
        drafts = await asyncio.to_thread(self._all_drafts)
        result = await ingest_drafts(self._session_factory, drafts)
        result.stale = await self._count_stale(drafts)
        return result

    async def _count_stale(self, drafts: list[ChunkDraft]) -> int:
        """Document chunks (anything not mined) whose fingerprint matches none of the current drafts."""
        current = {fingerprint(d.questions, d.answer) for d in drafts}
        async with self._session_factory() as session:
            rows = await session.execute(
                select(KnowledgeChunk.questions, KnowledgeChunk.answer).where(
                    KnowledgeChunk.content_type != mining.MINED_CONTENT_TYPE
                )
            )
            return sum(fingerprint(q, a) not in current for q, a in rows.all())

    async def build_docs(self) -> IngestResult:
        async with self._exclusive():
            return await self._build_docs()

    def _new_manual_path(self, content_type: str) -> Path:
        folder = self._docs_dir / MANUAL_DIR
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        path = folder / f"{stamp}-{content_type}.md"
        n = 1
        while path.exists():
            path = folder / f"{stamp}-{n}-{content_type}.md"
            n += 1
        return path

    async def add_manual(self, text: str, content_type: str, *, vectorize: bool) -> IngestResult:
        self._check_type(content_type)
        async with self._exclusive():
            path = self._new_manual_path(content_type)
            path.write_text(f"<!-- content_type: {content_type} -->\n{text.strip()}\n", encoding="utf-8")
            committed = False
            try:
                drafts = await asyncio.to_thread(self._drafts_for, path)
                async with self._session_factory() as session:
                    async with session.begin():
                        result = await ingest_drafts_in_session(session, drafts)
                    committed = True  # the rows exist now: the file that backs them must stay
            except BaseException:
                # Only remove the file when nothing was committed. A cancellation or error after the commit
                # (e.g. while closing the session) keeps it, so a later rebuild still has the entry.
                if not committed:
                    path.unlink(missing_ok=True)
                raise
            if result.inserted == 0:
                path.unlink(missing_ok=True)
            elif vectorize:
                await self._vectorize()
            return result

    # --- vectorize / status ----------------------------------------------

    async def _vectorize(self, limit: int | None = None) -> VectorizeResult:
        return await vectorize_pending(
            self._session_factory,
            self._embedder,
            self._store,
            batch_size=self._settings.kb_vectorize_batch,
            limit=limit,
        )

    async def vectorize(self, limit: int | None = None) -> VectorizeResult:
        async with self._exclusive():
            return await self._vectorize(limit)

    async def status(self) -> KbStatus:
        return await kb_status(self._session_factory, self._store)

    # --- mining ----------------------------------------------------------

    async def seed_history(self) -> int:
        async with self._exclusive():
            return await mining.seed_history(self._session_factory, self._docs_dir / HISTORY_SEED)

    async def mine(self) -> tuple[ExtractResult, DedupeResult]:
        if self._extractor is None:
            raise RuntimeError("mining needs an LLM extractor; none is configured")
        async with self._exclusive():
            extracted = await mining.extract_pending_conversations(
                self._session_factory, self._extractor, batch_size=self._settings.kb_mine_batch_size
            )
            deduped = await mining.dedupe_and_promote(
                self._session_factory, self._embedder, threshold=self._settings.kb_dedup_threshold
            )
            return extracted, deduped

    async def mining_status(self) -> dict:
        async with self._session_factory() as session:
            by_status = dict(
                (
                    await session.execute(
                        select(QaExtractionStaging.status, func.count()).group_by(QaExtractionStaging.status)
                    )
                ).all()
            )
            batches, mined, empty = (
                await session.execute(
                    select(
                        func.count(func.distinct(QaMinedConversation.batch_no)),
                        func.count(),
                        func.coalesce(func.sum(case((QaMinedConversation.pair_count == 0, 1), else_=0)), 0),
                    )
                )
            ).one()
        return {
            "extracted": int(by_status.get("extracted", 0)),
            "kept": int(by_status.get("kept", 0)),
            "discarded": int(by_status.get("discarded", 0)),
            "batches": int(batches),
            "mined_conversations": int(mined),
            "empty_conversations": int(empty),
        }

    async def staging_rows(self, limit: int = 200) -> list[dict]:
        async with self._session_factory() as session:
            rows = (
                (
                    await session.execute(
                        select(QaExtractionStaging).order_by(QaExtractionStaging.id.desc()).limit(limit)
                    )
                )
                .scalars()
                .all()
            )
        return [
            {
                "id": r.id,
                "batch_no": r.batch_no,
                "source_ref": r.source_ref,
                "question": r.question,
                "answer": r.answer,
                "category": r.category,
                "status": r.status,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]

    # --- search / rebuild ------------------------------------------------

    async def search(
        self,
        query: str,
        *,
        strategy: Strategy = "hybrid_rerank",
        product_category: str | None = None,
        rewrite: bool = True,
    ) -> tuple[PipelineResult, dict[int, dict[str, float | None]]]:
        """Retrieval self-test: the pipeline result (with its gate status) plus every route's score per chunk."""
        if self._pipeline is None:
            raise RuntimeError("search needs a retrieval pipeline; none is configured")
        result = await self._pipeline.run(
            query, strategy=strategy, product_category=product_category, rewrite=rewrite
        )
        # Score the already-understood question, so the routes see exactly what the strategy saw.
        scores = await self._pipeline.route_scores(
            result.standard_question, product_category=product_category, rewrite=False
        )
        return result, scores

    async def get_chunk(self, chunk_id: int) -> KnowledgeChunk | None:
        """A `done` chunk by id (what a citation points at); None when missing or not vectorized yet."""
        async with self._session_factory() as session:
            return (
                await session.execute(
                    select(KnowledgeChunk).where(
                        KnowledgeChunk.id == chunk_id, KnowledgeChunk.vectorize_status == "done"
                    )
                )
            ).scalar_one_or_none()

    async def rebuild(self) -> dict:
        """Spec 7.3: drop Milvus, empty knowledge_chunks, re-ingest docs + manual, re-promote kept, vectorize.

        The staging tables are left alone.
        """
        async with self._exclusive():
            # Read and chunk every material before dropping anything: an invalid file aborts with nothing lost.
            drafts = await asyncio.to_thread(self._all_drafts)
            # Empty MySQL inside an open transaction, drop Milvus, then commit: a MySQL failure rolls back before
            # Milvus is touched, and a Milvus failure rolls MySQL back, so rows are never `done` without vectors.
            async with self._session_factory() as session, session.begin():
                # prev/next are self-referencing FKs: clear them first so the bulk delete never trips them.
                await session.execute(update(KnowledgeChunk).values(prev_chunk_id=None, next_chunk_id=None))
                await session.execute(delete(KnowledgeChunk))
                await asyncio.to_thread(self._store.drop)
            docs = await ingest_drafts(self._session_factory, drafts)
            mined = await mining.repromote_kept(self._session_factory)
            vectorized = await self._vectorize()
            return {
                "docs_inserted": docs.inserted,
                "mined_inserted": mined.inserted,
                "vectorized": vectorized.processed,
                "remaining": vectorized.remaining,
            }
