"""Conversation mining: seed history, batched LLM extraction into staging, whole-set dedupe, promotion."""

import asyncio
import logging
import re
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel
from sqlalchemy import func, select

from app.db.engine import split_sql_statements
from app.db.models import Conversation, KnowledgeChunk, Message, QaExtractionStaging, QaMinedConversation
from app.knowledge.embedder import Embedder
from app.knowledge.ingest import IngestResult, ingest_drafts, ingest_drafts_in_session
from app.knowledge.types import CATEGORIES, ChunkDraft, is_key_clause
from app.prompts.mining import MINING_PROMPT

logger = logging.getLogger(__name__)

SEED_USER_PREFIX = "seed-history-"
# Conversations created by the eval harness (evals/run_prompt_eval.py, run_postage_probe.py) are never mined:
# their answers come from the knowledge base itself and would feed it back into itself.
EVAL_USER_ID = "eval-user"
MINED_CONTENT_TYPE = "mined"
MAX_MERGED_QUESTIONS = 5


class MinedPair(BaseModel):
    question: str
    answer: str
    category: Literal[*CATEGORIES]
    source_conversation_id: int


class MinedPairs(BaseModel):
    pairs: list[MinedPair]


@dataclass
class Transcript:
    conversation_id: int
    lines: list[tuple[str, str]]  # ("user" | "assistant", text)


Extractor = Callable[[list[Transcript]], Awaitable[list[MinedPair]]]


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# --- LLM extractor ------------------------------------------------------


def render_transcripts(transcripts: list[Transcript]) -> str:
    blocks = []
    for t in transcripts:
        body = "\n".join(f"{role}: {text}" for role, text in t.lines)
        blocks.append(f"=== conversation id: {t.conversation_id} ===\n{body}")
    return "\n\n".join(blocks)


_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Phone-like: digits with spaces / dashes / dots / parentheses / a leading +; judged by digit count.
_PHONE_RE = re.compile(r"\+?\(?\d[\d\s().\-]{5,}\d")
_TOKEN_RE = re.compile(r"\b[A-Za-z0-9]{6,}\b")
_NUMBER_UNIT_RE = re.compile(r"\d+[A-Za-z]{1,4}")  # 5000mAh, 1080p: a measurement, not an id
_DIGIT_RUN_RE = re.compile(r"(?<![\w.,])\d{4,}(?![\w,])")  # letter-adjacent runs fall to the token rule
_PRICE_BEFORE_RE = re.compile(r"[$€£]\s?$")
_AFTER_NUMBER_OK_RE = re.compile(
    r"^(?:\.\d+)?\s*(?:USD|dollars?|EUR|euros?|GBP|pounds?"
    r"|(?:business\s+|working\s+|calendar\s+)?(?:days?|hours?|weeks?|months?|years?|minutes?))\b",
    re.IGNORECASE,
)


def contains_private_data(text: str) -> bool:
    """Ruling R12: emails, phone-like numbers and order / tracking-like tokens never enter the KB."""
    if _EMAIL_RE.search(text):
        return True
    if any(sum(c.isdigit() for c in m.group()) >= 7 for m in _PHONE_RE.finditer(text)):
        return True
    for m in _TOKEN_RE.finditer(text):
        token = m.group()
        has_digit = any(c.isdigit() for c in token)
        has_alpha = any(c.isalpha() for c in token)
        if has_digit and has_alpha and not _NUMBER_UNIT_RE.fullmatch(token):
            return True
    for m in _DIGIT_RUN_RE.finditer(text):
        if _PRICE_BEFORE_RE.search(text[: m.start()]) or _AFTER_NUMBER_OK_RE.match(text[m.end() :]):
            continue
        return True
    return False


def build_llm_extractor(model: BaseChatModel, method: str) -> Extractor:
    chain = MINING_PROMPT | model.with_structured_output(MinedPairs, method=method)
    categories = ", ".join(CATEGORIES)

    async def extract(transcripts: list[Transcript]) -> list[MinedPair]:
        if not transcripts:
            return []
        result = await chain.ainvoke({"transcripts": render_transcripts(transcripts), "categories": categories})
        if not isinstance(result, MinedPairs):
            raise TypeError(f"mining returned {type(result).__name__}, expected MinedPairs")
        batch_ids = {t.conversation_id for t in transcripts}
        kept = []
        for p in result.pairs:
            if p.source_conversation_id not in batch_ids:
                logger.warning("dropping mined pair with foreign conversation id %s", p.source_conversation_id)
                continue
            if not p.question.strip() or not p.answer.strip():
                continue
            if contains_private_data(p.question) or contains_private_data(p.answer):
                logger.warning("dropping mined pair with personal data from conversation %s", p.source_conversation_id)
                continue
            kept.append(p)
        return kept

    return extract


# --- seed ---------------------------------------------------------------


async def seed_history(session_factory, sql_path: Path) -> int:
    """Load the seed history conversations once; returns the number of conversations inserted (0 if present)."""
    pattern = f"{SEED_USER_PREFIX}%"
    async with session_factory() as session, session.begin():
        present = await session.scalar(
            select(func.count()).select_from(Conversation).where(Conversation.user_id.like(pattern))
        )
        if present:
            return 0
        conn = await session.connection()
        for stmt in split_sql_statements(sql_path):
            if not stmt or stmt.upper().startswith("SET NAMES"):
                continue
            # exec_driver_sql: text() would treat ":" inside the dialogue as bind parameters.
            await conn.exec_driver_sql(stmt)
        return await session.scalar(
            select(func.count()).select_from(Conversation).where(Conversation.user_id.like(pattern))
        )


# --- extraction ---------------------------------------------------------


@dataclass
class ExtractResult:
    batches: int  # batches sent to the extractor (including failed ones)
    conversations: int  # conversations recorded as mined in this run
    pairs: int  # staging rows written in this run
    failed_batches: int


async def pending_transcripts(session) -> list[Transcript]:
    """Conversations not yet mined that have at least one user and one assistant text message."""
    mined = select(QaMinedConversation.conversation_id)
    eval_runs = select(Conversation.id).where(Conversation.user_id == EVAL_USER_ID)
    rows = await session.execute(
        select(Message.conversation_id, Message.role, Message.content)
        .where(
            Message.role.in_(("user", "assistant")),
            Message.content.is_not(None),
            Message.conversation_id.not_in(mined),
            Message.conversation_id.not_in(eval_runs),
        )
        .order_by(Message.conversation_id, Message.id)
    )
    lines: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for conv_id, role, content in rows.all():
        text = content.strip()
        if text:
            lines[conv_id].append((role, text))
    return [
        Transcript(conv_id, conv_lines)
        for conv_id, conv_lines in sorted(lines.items())
        if {"user", "assistant"} <= {role for role, _ in conv_lines}
    ]


async def extract_pending_conversations(
    session_factory, extractor: Extractor, *, batch_size: int, now: Callable[[], datetime] = utcnow
) -> ExtractResult:
    async with session_factory() as session:
        transcripts = await pending_transcripts(session)

    stamp = now().strftime("%Y%m%d%H%M%S")
    result = ExtractResult(batches=0, conversations=0, pairs=0, failed_batches=0)
    for seq, start in enumerate(range(0, len(transcripts), batch_size), start=1):
        batch = transcripts[start : start + batch_size]
        batch_no = f"mine-{stamp}-{seq}"
        result.batches += 1
        try:
            pairs = await extractor(batch)
        except Exception:
            logger.exception("mining batch %s failed; its conversations will be retried next run", batch_no)
            result.failed_batches += 1
            continue

        batch_ids = {t.conversation_id for t in batch}
        pairs = [p for p in pairs if p.source_conversation_id in batch_ids]
        counts: dict[int, int] = defaultdict(int)
        for p in pairs:
            counts[p.source_conversation_id] += 1
        mined_at = now()
        async with session_factory() as session, session.begin():
            session.add_all(
                QaExtractionStaging(
                    batch_no=batch_no,
                    source_ref=f"conversation:{p.source_conversation_id}",
                    question=p.question.strip(),
                    answer=p.answer.strip(),
                    category=p.category,
                    status="extracted",
                )
                for p in pairs
            )
            session.add_all(
                QaMinedConversation(
                    conversation_id=t.conversation_id,
                    batch_no=batch_no,
                    pair_count=counts[t.conversation_id],
                    mined_at=mined_at,
                )
                for t in batch
            )
        result.conversations += len(batch)
        result.pairs += len(pairs)
    return result


# --- dedupe & promote ---------------------------------------------------


@dataclass
class DedupeResult:
    kept: int
    discarded: int
    inserted: int


def _question_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _draft(row: QaExtractionStaging) -> ChunkDraft:
    return ChunkDraft(
        category=row.category,
        questions=row.question,
        answer=row.answer,
        section_path=None,
        content_type=MINED_CONTENT_TYPE,
        is_key_clause=is_key_clause(row.answer),
        group_key=f"mined#{row.id}",
    )


async def dedupe_and_promote(session_factory, embedder: Embedder, *, threshold: float) -> DedupeResult:
    """Spec 8.3: question-vs-question dedupe of all `extracted` rows, then promotion, in one transaction.

    A kept row's `question` column holds its merged question lines (newline-separated), so the merged
    phrasings survive `repromote_kept`.
    """
    async with session_factory() as session, session.begin():
        extracted = (
            (
                await session.execute(
                    select(QaExtractionStaging)
                    .where(QaExtractionStaging.status == "extracted")
                    .order_by(QaExtractionStaging.id)
                )
            )
            .scalars()
            .all()
        )
        if not extracted:
            return DedupeResult(kept=0, discarded=0, inserted=0)

        kept_questions = (
            await session.execute(select(QaExtractionStaging.question).where(QaExtractionStaging.status == "kept"))
        ).scalars()
        chunk_questions = (await session.execute(select(KnowledgeChunk.questions))).scalars()
        reference = [line for text in [*kept_questions, *chunk_questions] for line in _question_lines(text)]

        new_texts = [row.question.strip() for row in extracted]
        vectors = await asyncio.to_thread(embedder.encode, new_texts + reference)
        new_vecs, ref_vecs = vectors[: len(new_texts)], vectors[len(new_texts) :]

        winners: list[tuple[QaExtractionStaging, list[float], list[str]]] = []
        discarded = 0
        for row, text, vec in zip(extracted, new_texts, new_vecs):
            if ref_vecs and max(_dot(vec, r) for r in ref_vecs) >= threshold:
                row.status = "discarded"  # already known: existing chunks are left untouched
                discarded += 1
                continue
            best, best_score = None, -1.0
            for winner in winners:
                score = _dot(vec, winner[1])
                if score > best_score:
                    best, best_score = winner, score
            if best is not None and best_score >= threshold:
                row.status = "discarded"
                discarded += 1
                merged = best[2]
                if len(merged) < MAX_MERGED_QUESTIONS and _norm(text) not in {_norm(q) for q in merged}:
                    merged.append(text)
                continue
            winners.append((row, vec, [text]))

        for row, _, merged in winners:
            row.status = "kept"
            row.question = "\n".join(merged)
        await session.flush()
        ingested = await ingest_drafts_in_session(session, [_draft(row) for row, _, _ in winners])
        return DedupeResult(kept=len(winners), discarded=discarded, inserted=ingested.inserted)


async def repromote_kept(session_factory) -> IngestResult:
    """Re-insert every kept staging row into knowledge_chunks (fingerprints skip ones still present)."""
    async with session_factory() as session:
        rows = (
            (
                await session.execute(
                    select(QaExtractionStaging)
                    .where(QaExtractionStaging.status == "kept")
                    .order_by(QaExtractionStaging.id)
                )
            )
            .scalars()
            .all()
        )
    return await ingest_drafts(session_factory, [_draft(row) for row in rows])
