from datetime import datetime
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableLambda
from sqlalchemy import delete, func, select

from app.db.models import Conversation, KnowledgeChunk, Message, QaExtractionStaging, QaMinedConversation
from app.knowledge.ingest import ingest_drafts
from app.knowledge.mining import (
    EVAL_USER_ID,
    MinedPair,
    MinedPairs,
    Transcript,
    build_llm_extractor,
    dedupe_and_promote,
    extract_pending_conversations,
    repromote_kept,
    seed_history,
)
from app.knowledge.types import ChunkDraft
from tests.knowledge.fakes import FakeEmbedder

SEED_SQL = Path(__file__).resolve().parents[2] / "data" / "kb" / "history_seed.sql"
ALIASES = {"postage": "delivery", "shipping": "delivery", "fee": "cost", "charge": "cost"}
FIXED_NOW = datetime(2026, 11, 13, 8, 30, 0)


def fixed_now() -> datetime:
    return FIXED_NOW


async def add_conversation(session_factory, conv_id: int, lines: list[tuple[str, str | None]]) -> None:
    async with session_factory() as s, s.begin():
        s.add(Conversation(id=conv_id, user_id=f"u-{conv_id}", status="已结束"))
        await s.flush()
        for role, content in lines:
            s.add(Message(conversation_id=conv_id, role=role, content=content))


def qa_lines(q: str, a: str) -> list[tuple[str, str]]:
    return [("user", q), ("assistant", a)]


class FakeExtractor:
    """Returns preset pairs per conversation id; records every batch it was called with."""

    def __init__(self, by_conv: dict[int, list[tuple[str, str, str]]], fail_calls: set[int] | None = None):
        self.by_conv = by_conv
        self.fail_calls = fail_calls or set()
        self.calls: list[list[Transcript]] = []

    async def __call__(self, transcripts: list[Transcript]) -> list[MinedPair]:
        self.calls.append(transcripts)
        if len(self.calls) in self.fail_calls:
            raise RuntimeError("upstream LLM failed")
        out = []
        for t in transcripts:
            for q, a, cat in self.by_conv.get(t.conversation_id, []):
                out.append(MinedPair(question=q, answer=a, category=cat, source_conversation_id=t.conversation_id))
        return out


async def staging_rows(session_factory):
    async with session_factory() as s:
        return (await s.execute(select(QaExtractionStaging).order_by(QaExtractionStaging.id))).scalars().all()


async def mined_rows(session_factory):
    async with session_factory() as s:
        return (
            (await s.execute(select(QaMinedConversation).order_by(QaMinedConversation.conversation_id)))
            .scalars()
            .all()
        )


async def chunk_rows(session_factory):
    async with session_factory() as s:
        return (await s.execute(select(KnowledgeChunk).order_by(KnowledgeChunk.id))).scalars().all()


async def add_staging(session_factory, rows: list[tuple[str, str, str]], status: str = "extracted") -> None:
    async with session_factory() as s, s.begin():
        for q, a, cat in rows:
            s.add(
                QaExtractionStaging(
                    batch_no="mine-test-1", source_ref="conversation:1", question=q, answer=a, category=cat, status=status
                )
            )


# --- seed ---------------------------------------------------------------


async def test_seed_history_idempotent(session_factory):
    first = await seed_history(session_factory, SEED_SQL)
    assert first == 30
    second = await seed_history(session_factory, SEED_SQL)
    assert second == 0
    async with session_factory() as s:
        count = await s.scalar(
            select(func.count()).select_from(Conversation).where(Conversation.user_id.like("seed-history-%"))
        )
        ids = (await s.execute(select(Conversation.id).order_by(Conversation.id))).scalars().all()
    assert count == 30
    assert ids[0] == 900001 and ids[-1] == 900030


async def test_seed_history_is_minable_english(session_factory):
    await seed_history(session_factory, SEED_SQL)
    extractor = FakeExtractor({})
    res = await extract_pending_conversations(session_factory, extractor, batch_size=10, now=fixed_now)
    assert res.conversations == 30 and res.batches == 3
    for batch in extractor.calls:
        for t in batch:
            assert any(r == "user" for r, _ in t.lines) and any(r == "assistant" for r, _ in t.lines)
            for _, text in t.lines:
                assert text.isascii()


# --- extraction ---------------------------------------------------------


async def test_extract_writes_staging_and_marks_mined(session_factory):
    await add_conversation(session_factory, 1, qa_lines("How much is postage?", "Standard delivery costs 4.99 USD."))
    await add_conversation(session_factory, 2, qa_lines("Return window?", "You can return within 30 days."))
    extractor = FakeExtractor(
        {
            1: [("How much is postage?", "Standard delivery costs 4.99 USD.", "delivery")],
            2: [
                ("How long do I have to return?", "You can return within 30 days.", "returns"),
                ("Can I return used items?", "Items must be unused.", "returns"),
            ],
        }
    )
    res = await extract_pending_conversations(session_factory, extractor, batch_size=10, now=fixed_now)
    assert (res.batches, res.conversations, res.pairs, res.failed_batches) == (1, 2, 3, 0)

    rows = await staging_rows(session_factory)
    assert [r.source_ref for r in rows] == ["conversation:1", "conversation:2", "conversation:2"]
    assert {r.status for r in rows} == {"extracted"}
    assert {r.batch_no for r in rows} == {"mine-20261113083000-1"}
    assert rows[0].category == "delivery" and rows[0].question == "How much is postage?"

    mined = await mined_rows(session_factory)
    assert [(m.conversation_id, m.pair_count, m.batch_no) for m in mined] == [
        (1, 1, "mine-20261113083000-1"),
        (2, 2, "mine-20261113083000-1"),
    ]
    # Transcripts carry only user / assistant text, in order.
    assert extractor.calls[0][0].lines == [("user", "How much is postage?"), ("assistant", "Standard delivery costs 4.99 USD.")]


async def test_extract_batches_by_batch_size(session_factory):
    for i in range(1, 6):
        await add_conversation(session_factory, i, qa_lines(f"q{i}", f"a{i}"))
    extractor = FakeExtractor({})
    res = await extract_pending_conversations(session_factory, extractor, batch_size=2, now=fixed_now)
    assert res.batches == 3
    assert [[t.conversation_id for t in b] for b in extractor.calls] == [[1, 2], [3, 4], [5]]
    assert [m.batch_no for m in await mined_rows(session_factory)] == [
        "mine-20261113083000-1",
        "mine-20261113083000-1",
        "mine-20261113083000-2",
        "mine-20261113083000-2",
        "mine-20261113083000-3",
    ]


async def test_zero_pair_conversation_marked_and_skipped_next_time(session_factory):
    await add_conversation(session_factory, 1, qa_lines("hi there", "Hello! How can I help?"))
    extractor = FakeExtractor({})
    res = await extract_pending_conversations(session_factory, extractor, batch_size=10, now=fixed_now)
    assert res.conversations == 1 and res.pairs == 0
    assert [(m.conversation_id, m.pair_count) for m in await mined_rows(session_factory)] == [(1, 0)]

    again = await extract_pending_conversations(session_factory, extractor, batch_size=10, now=fixed_now)
    assert (again.batches, again.conversations, again.pairs) == (0, 0, 0)
    assert len(extractor.calls) == 1


async def test_mined_conversation_is_not_reextracted(session_factory):
    await add_conversation(session_factory, 1, qa_lines("Return window?", "Within 30 days."))
    extractor = FakeExtractor({1: [("Return window?", "Within 30 days.", "returns")]})
    await extract_pending_conversations(session_factory, extractor, batch_size=10, now=fixed_now)
    await add_conversation(session_factory, 2, qa_lines("Refund time?", "5 to 7 business days."))
    extractor.by_conv[2] = [("Refund time?", "5 to 7 business days.", "refunds")]

    res = await extract_pending_conversations(session_factory, extractor, batch_size=10, now=fixed_now)
    assert res.conversations == 1 and res.pairs == 1
    assert [t.conversation_id for t in extractor.calls[1]] == [2]
    assert [r.source_ref for r in await staging_rows(session_factory)] == ["conversation:1", "conversation:2"]


async def test_failed_batch_writes_nothing_and_retries_next_run(session_factory):
    for i in range(1, 4):
        await add_conversation(session_factory, i, qa_lines(f"q{i}", f"a{i}"))
    by_conv = {i: [(f"q{i}", f"a{i}", "other")] for i in range(1, 4)}
    extractor = FakeExtractor(by_conv, fail_calls={1})
    res = await extract_pending_conversations(session_factory, extractor, batch_size=2, now=fixed_now)
    assert (res.batches, res.failed_batches, res.conversations, res.pairs) == (2, 1, 1, 1)
    assert [m.conversation_id for m in await mined_rows(session_factory)] == [3]
    assert [r.source_ref for r in await staging_rows(session_factory)] == ["conversation:3"]

    retry = FakeExtractor(by_conv)
    res2 = await extract_pending_conversations(session_factory, retry, batch_size=2, now=fixed_now)
    assert (res2.failed_batches, res2.conversations, res2.pairs) == (0, 2, 2)
    assert [[t.conversation_id for t in b] for b in retry.calls] == [[1, 2]]
    assert [m.conversation_id for m in await mined_rows(session_factory)] == [1, 2, 3]


async def test_tool_only_and_empty_conversations_skipped(session_factory):
    await add_conversation(session_factory, 1, [])  # no messages at all
    await add_conversation(session_factory, 2, [("user", "Where is my order?")])  # no assistant reply
    await add_conversation(
        session_factory, 3, [("user", "Where is order A1001?"), ("assistant", None), ("tool", '{"status": "shipped"}')]
    )
    await add_conversation(
        session_factory,
        4,
        [("user", "Status?"), ("assistant", None), ("tool", '{"ok": true}'), ("assistant", "It has shipped.")],
    )
    extractor = FakeExtractor({})
    res = await extract_pending_conversations(session_factory, extractor, batch_size=10, now=fixed_now)
    assert res.conversations == 1
    assert len(extractor.calls) == 1
    (only,) = extractor.calls[0]
    assert only.conversation_id == 4
    assert only.lines == [("user", "Status?"), ("assistant", "It has shipped.")]
    assert [m.conversation_id for m in await mined_rows(session_factory)] == [4]


async def test_eval_harness_conversations_are_not_mined(session_factory):
    await add_conversation(session_factory, 1, qa_lines("Do you ship abroad?", "Yes, to the EU and the UK."))
    async with session_factory() as s, s.begin():
        s.add(Conversation(id=2, user_id=EVAL_USER_ID, status="closed"))
        await s.flush()
        s.add_all(
            [
                Message(conversation_id=2, role="user", content="How much is postage?"),
                Message(conversation_id=2, role="assistant", content="Standard delivery costs 4.99 USD."),
            ]
        )
    extractor = FakeExtractor({})
    res = await extract_pending_conversations(session_factory, extractor, batch_size=10, now=fixed_now)
    assert res.conversations == 1
    assert [t.conversation_id for t in extractor.calls[0]] == [1]
    assert [m.conversation_id for m in await mined_rows(session_factory)] == [1]


# --- dedupe & promote ---------------------------------------------------


async def test_dedupe_discards_similar_and_merges_questions(session_factory):
    await add_staging(
        session_factory,
        [
            ("What is the postage cost?", "Standard delivery costs 4.99 USD.", "delivery"),
            ("What is the shipping fee?", "It is 4.99 USD for standard delivery.", "delivery"),
            ("What is the delivery charge?", "Delivery is 4.99 USD.", "delivery"),
            ("How long do refunds take?", "Refunds arrive within 5 to 7 business days.", "refunds"),
        ],
    )
    res = await dedupe_and_promote(session_factory, FakeEmbedder(aliases=ALIASES), threshold=0.88)
    assert (res.kept, res.discarded, res.inserted) == (2, 2, 2)

    rows = await staging_rows(session_factory)
    assert [r.status for r in rows] == ["kept", "discarded", "discarded", "kept"]
    chunks = await chunk_rows(session_factory)
    assert len(chunks) == 2
    delivery = chunks[0]
    assert delivery.questions.split("\n") == [
        "What is the postage cost?",
        "What is the shipping fee?",
        "What is the delivery charge?",
    ]
    assert delivery.answer == "Standard delivery costs 4.99 USD."
    assert delivery.category == "delivery"
    assert delivery.content_type == "mined"
    assert delivery.section_path is None
    assert delivery.vectorize_status == "pending"
    assert delivery.is_key_clause is True  # "4.99 USD"
    assert delivery.prev_chunk_id is None and delivery.next_chunk_id is None
    assert chunks[1].questions == "How long do refunds take?"


async def test_dedupe_merge_caps_at_five_and_dedupes_questions(session_factory):
    qs = [
        "What is the postage cost?",
        "what is the postage cost?",  # same question, different case: not added twice
        "What is the shipping cost?",
        "What is the delivery cost?",
        "What is the postage fee?",
        "What is the shipping fee?",
        "What is the delivery fee?",
    ]
    await add_staging(session_factory, [(q, "4.99 USD.", "delivery") for q in qs])
    res = await dedupe_and_promote(session_factory, FakeEmbedder(aliases=ALIASES), threshold=0.88)
    assert (res.kept, res.discarded) == (1, 6)
    (chunk,) = await chunk_rows(session_factory)
    assert chunk.questions.split("\n") == [
        "What is the postage cost?",
        "What is the shipping cost?",
        "What is the delivery cost?",
        "What is the postage fee?",
        "What is the shipping fee?",
    ]


async def test_dedupe_against_existing_chunk(session_factory):
    existing = ChunkDraft(
        "Shopping FAQ > Delivery",
        "How much does shipping cost?\nWhat are the delivery charges?",
        "Standard delivery costs 4.99 USD.",
        "Shopping FAQ > Delivery",
        "faq",
        True,
        "faq#0:Delivery",
    )
    await ingest_drafts(session_factory, [existing])
    await add_staging(session_factory, [("How much does postage cost?", "Postage is 4.99 USD.", "delivery")])

    res = await dedupe_and_promote(session_factory, FakeEmbedder(aliases=ALIASES), threshold=0.88)
    assert (res.kept, res.discarded, res.inserted) == (0, 1, 0)
    assert [r.status for r in await staging_rows(session_factory)] == ["discarded"]
    (chunk,) = await chunk_rows(session_factory)
    assert chunk.questions == existing.questions  # the existing chunk is not modified


async def test_dedupe_against_previously_kept_row(session_factory):
    await add_staging(session_factory, [("What is the postage cost?", "4.99 USD.", "delivery")])
    await dedupe_and_promote(session_factory, FakeEmbedder(aliases=ALIASES), threshold=0.88)
    async with session_factory() as s, s.begin():
        await s.execute(delete(KnowledgeChunk))  # only the kept staging row remains to match against
    await add_staging(session_factory, [("What is the shipping fee?", "Shipping is 4.99 USD.", "delivery")])
    res = await dedupe_and_promote(session_factory, FakeEmbedder(aliases=ALIASES), threshold=0.88)
    assert (res.kept, res.discarded, res.inserted) == (0, 1, 0)


async def test_dedupe_rerun_does_not_duplicate(session_factory):
    await add_staging(
        session_factory,
        [
            ("What is the postage cost?", "4.99 USD.", "delivery"),
            ("How long do refunds take?", "5 to 7 business days.", "refunds"),
        ],
    )
    embedder = FakeEmbedder(aliases=ALIASES)
    first = await dedupe_and_promote(session_factory, embedder, threshold=0.88)
    assert first.inserted == 2
    second = await dedupe_and_promote(session_factory, embedder, threshold=0.88)
    assert (second.kept, second.discarded, second.inserted) == (0, 0, 0)
    assert len(await chunk_rows(session_factory)) == 2


async def test_dedupe_with_nothing_extracted_does_not_embed(session_factory):
    embedder = FakeEmbedder()
    res = await dedupe_and_promote(session_factory, embedder, threshold=0.88)
    assert (res.kept, res.discarded, res.inserted) == (0, 0, 0)
    assert embedder.calls == []


async def test_repromote_kept_after_truncate(session_factory):
    await add_staging(
        session_factory,
        [
            ("What is the postage cost?", "Standard delivery costs 4.99 USD.", "delivery"),
            ("What is the shipping fee?", "4.99 USD.", "delivery"),
            ("How long do refunds take?", "5 to 7 business days.", "refunds"),
        ],
    )
    await dedupe_and_promote(session_factory, FakeEmbedder(aliases=ALIASES), threshold=0.88)
    before = [(c.category, c.questions, c.answer, c.content_type) for c in await chunk_rows(session_factory)]
    async with session_factory() as s, s.begin():
        await s.execute(delete(KnowledgeChunk))

    res = await repromote_kept(session_factory)
    assert res.inserted == 2
    after = [(c.category, c.questions, c.answer, c.content_type) for c in await chunk_rows(session_factory)]
    assert after == before  # merged questions survive the rebuild
    again = await repromote_kept(session_factory)
    assert again.inserted == 0 and again.duplicates == 2


# --- LLM extractor ------------------------------------------------------


class FakeStructuredModel:
    def __init__(self, result: MinedPairs):
        self.result = result
        self.seen: list = []
        self.schema = None
        self.method = None

    def with_structured_output(self, schema, method=None):
        self.schema, self.method = schema, method

        def run(prompt_value):
            self.seen.append(prompt_value.to_string())
            return self.result

        return RunnableLambda(run)


async def test_llm_extractor_drops_foreign_conversation_ids():
    model = FakeStructuredModel(
        MinedPairs(
            pairs=[
                MinedPair(question="Return window?", answer="30 days.", category="returns", source_conversation_id=7),
                MinedPair(question="Invented?", answer="x", category="other", source_conversation_id=999),
            ]
        )
    )
    extractor = build_llm_extractor(model, "function_calling")
    pairs = await extractor([Transcript(7, [("user", "How long can I return?"), ("assistant", "30 days.")])])
    assert [p.source_conversation_id for p in pairs] == [7]
    assert model.schema is MinedPairs and model.method == "function_calling"
    rendered = model.seen[0]
    assert "7" in rendered and "How long can I return?" in rendered and "gift cards" in rendered


async def test_llm_extractor_empty_batch_skips_model():
    model = FakeStructuredModel(MinedPairs(pairs=[]))
    extractor = build_llm_extractor(model, "json_schema")
    assert await extractor([]) == []
    assert model.seen == []


def test_mined_pair_rejects_unknown_category():
    with pytest.raises(ValueError):
        MinedPair(question="q", answer="a", category="shipping", source_conversation_id=1)


async def test_llm_extractor_drops_pairs_with_private_data():
    def pair(q, a):
        return MinedPair(question=q, answer=a, category="other", source_conversation_id=7)

    keep = [
        pair("How long does a refund take?", "Refunds take 5 to 7 business days."),
        pair("How much is delivery?", "Standard delivery costs 4.99 USD."),
        pair("When is shipping free?", "Shipping is free over 50 USD; returns are accepted within 30 days."),
        pair("What battery does the speaker have?", "It has a 5000mAh battery and a 24-hour runtime."),
    ]
    drop = [
        pair("Where is order 100245?", "It left the warehouse."),
        pair("Can you call me?", "We will call you at +1 (555) 010-2233."),
        pair("How do I get an invoice?", "We sent it to jane@example.com."),
        pair("What is the tracking number?", "Your tracking number is 1Z999AA10123456784."),
        pair("Where is my parcel?", "Parcel AB12CD34 is out for delivery."),
    ]
    model = FakeStructuredModel(MinedPairs(pairs=keep + drop))
    extractor = build_llm_extractor(model, "function_calling")
    pairs = await extractor([Transcript(7, [("user", "q"), ("assistant", "a")])])
    assert [p.answer for p in pairs] == [p.answer for p in keep]


def test_mining_prompt_never_extracts_phone_numbers():
    from app.prompts.mining import MINING_PROMPT

    system = MINING_PROMPT.messages[0].prompt.template
    assert "phone numbers" in system
