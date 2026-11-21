from datetime import datetime

from sqlalchemy import select, update

from app.db.models import Conversation, ConversationSummary
from app.memory import tokens
from app.repositories.conversations import ConversationRepository
from app.repositories.summaries import SUMMARY_GAP_MARKER, SummaryRepository

KW = {"inject_segments": 3, "inject_max_tokens": 10_000}


async def _conv_state(session_factory, conversation_id):
    async with session_factory() as session:
        return (await session.execute(select(Conversation).where(Conversation.id == conversation_id))).scalar_one()


async def test_append_segment_appends_and_projects_first_plus_last_three(session_factory):
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = SummaryRepository(session_factory)

    seqs = [
        await repo.append_segment(conversation_id, from_msg_id=n * 10 + 1, upto_msg_id=n * 10 + 10, content=f"seg{n}", **KW)
        for n in range(1, 5)
    ]

    assert seqs == [1, 2, 3, 4]
    conv = await _conv_state(session_factory, conversation_id)
    assert conv.summary_upto_msg_id == 50
    # M3: segment 1 is always kept; seg2..seg4 follow it without a gap, so there is no marker.
    assert conv.summary == "seg1\nseg2\nseg3\nseg4"
    assert await repo.recent(conversation_id, 2) == ["seg3", "seg4"]


async def test_append_segment_rejects_stale_boundary(session_factory):
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = SummaryRepository(session_factory)
    assert await repo.append_segment(conversation_id, from_msg_id=1, upto_msg_id=100, content="a", **KW) == 1

    assert await repo.append_segment(conversation_id, from_msg_id=1, upto_msg_id=90, content="b", **KW) is None

    async with session_factory() as session:
        count = len((await session.execute(select(ConversationSummary))).scalars().all())
    assert count == 1
    conv = await _conv_state(session_factory, conversation_id)
    assert conv.summary == "a" and conv.summary_upto_msg_id == 100


async def test_projection_keeps_first_segment_with_gap_marker(session_factory, monkeypatch):
    # Pin the divisor: at 1.5 chars/token all three 30-char segments (~62 tokens) exceed the cap of 55;
    # segment 1 + marker + segment 3 (~49) fits. Segment 2 (the oldest after segment 1) is the one dropped.
    monkeypatch.setattr(tokens, "_chars_per_token", 1.5)
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = SummaryRepository(session_factory)
    for n in (1, 2, 3):
        await repo.append_segment(
            conversation_id, from_msg_id=n, upto_msg_id=n * 10, content=f"{n}" * 30, inject_segments=3, inject_max_tokens=55
        )

    conv = await _conv_state(session_factory, conversation_id)
    assert conv.summary == "\n".join(["1" * 30, SUMMARY_GAP_MARKER, "3" * 30])


async def test_projection_marks_gap_beyond_inject_segments(session_factory):
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = SummaryRepository(session_factory)
    for n in range(1, 6):
        await repo.append_segment(conversation_id, from_msg_id=n * 10 + 1, upto_msg_id=n * 10 + 10, content=f"seg{n}", **KW)

    conv = await _conv_state(session_factory, conversation_id)
    assert conv.summary == "\n".join(["seg1", SUMMARY_GAP_MARKER, "seg3", "seg4", "seg5"])


async def test_projection_single_and_two_segments_have_no_marker(session_factory):
    conversation_id = await ConversationRepository(session_factory).create("alice")
    repo = SummaryRepository(session_factory)
    await repo.append_segment(conversation_id, from_msg_id=1, upto_msg_id=10, content="seg1", **KW)
    assert (await _conv_state(session_factory, conversation_id)).summary == "seg1"
    await repo.append_segment(conversation_id, from_msg_id=11, upto_msg_id=20, content="seg2", **KW)
    assert (await _conv_state(session_factory, conversation_id)).summary == "seg1\nseg2"


async def test_append_segment_keeps_updated_at(session_factory):
    """A background summary is not user activity: it must not reorder the sidebar (sorted by updated_at)."""
    conversation_id = await ConversationRepository(session_factory).create("alice")
    async with session_factory() as session:
        await session.execute(
            update(Conversation).where(Conversation.id == conversation_id).values(updated_at=datetime(2000, 1, 1))
        )
        await session.commit()
    await SummaryRepository(session_factory).append_segment(conversation_id, from_msg_id=1, upto_msg_id=5, content="x", **KW)
    conv = await _conv_state(session_factory, conversation_id)
    assert conv.updated_at == datetime(2000, 1, 1)
    assert (conv.summary_upto_msg_id, conv.summary) == (5, "x")  # the anchor and projection still move
