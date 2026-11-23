import asyncio
import logging
import time

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import select

from app.db.models import ConversationSummary
from app.memory.summarizer import Summarizer, build_compress_fn, build_summarize_fn, cap_batch
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.summaries import SummaryRepository

LOGGER = "app.memory.summarizer"


async def _setup(session_factory, fake, turns=4, compress=None, batch_max_tokens=1_000_000):
    convs = ConversationRepository(session_factory)
    msgs = MessageRepository(session_factory)
    cid = await convs.create("alice")
    ids: list[int] = []
    for n in range(turns):
        ids += list(
            (
                await msgs.append_turn(
                    cid,
                    [
                        HumanMessage(content=f"我想问一下订单 100{n} 的物流情况，已经好几天没有更新了，请帮我看看"),
                        AIMessage(content=f"好的，已为您查询订单 100{n}，目前显示运输中，预计两天内送达，请耐心等待"),
                    ],
                )
            ).messages.values()
        )
    summarizer = Summarizer(
        fake,
        msgs,
        convs,
        SummaryRepository(session_factory),
        max_chars=800,
        inject_segments=3,
        inject_max_tokens=600,
        batch_max_tokens=batch_max_tokens,
        compress=compress,
    )
    return summarizer, convs, cid, ids


async def _segments(session_factory, cid):
    async with session_factory() as session:
        stmt = select(ConversationSummary).where(ConversationSummary.conversation_id == cid).order_by(ConversationSummary.seq)
        return list((await session.execute(stmt)).scalars().all())


async def _settle(summarizer, cid):
    while summarizer.running(cid):
        await asyncio.sleep(0.01)


async def test_schedule_returns_immediately(session_factory):
    async def fake(dialogue, background):
        await asyncio.sleep(0.2)
        return "用户询问订单物流"

    summarizer, convs, cid, ids = await _setup(session_factory, fake)
    t0 = time.monotonic()
    assert summarizer.schedule(cid, 0, ids[3]) is True
    assert time.monotonic() - t0 < 0.05
    assert summarizer.running(cid)
    await _settle(summarizer, cid)
    assert len(await _segments(session_factory, cid)) == 1
    assert (await convs.get_anchors(cid)).summary_upto == ids[3]


async def test_single_flight_skips_second_schedule(session_factory, caplog):
    async def fake(dialogue, background):
        await asyncio.sleep(0.1)
        return "梗概"

    summarizer, _, cid, ids = await _setup(session_factory, fake)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert summarizer.schedule(cid, 0, ids[3]) is True
        assert summarizer.schedule(cid, 0, ids[3]) is False
        await _settle(summarizer, cid)
    assert any("summary skip" in r.message and "reason=running" in r.message for r in caplog.records)
    assert len(await _segments(session_factory, cid)) == 1


async def test_covered_range_skipped(session_factory, caplog):
    calls = []

    async def fake(dialogue, background):
        calls.append(dialogue)
        return "梗概"

    summarizer, _, cid, ids = await _setup(session_factory, fake)
    summarizer.schedule(cid, 0, ids[3])
    await _settle(summarizer, cid)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[3])  # stale caller anchor: already covered
        await _settle(summarizer, cid)
    assert any("reason=covered" in r.message for r in caplog.records)
    assert len(calls) == 1 and len(await _segments(session_factory, cid)) == 1


async def test_stale_upto_summarizes_only_after_stored_anchor(session_factory, caplog):
    # Race (final review I1): the caller read summary_upto before an earlier task advanced it, so the scheduled
    # range (upto, layer1_from] overlaps a segment that already exists. Only (fresh, layer1_from] is summarized.
    seen = []

    async def fake(dialogue, background):
        seen.append(dialogue)
        return f"第{len(seen)}段梗概"

    summarizer, convs, cid, ids = await _setup(session_factory, fake)
    summarizer.schedule(cid, 0, ids[3])
    await _settle(summarizer, cid)
    assert (await convs.get_anchors(cid)).summary_upto == ids[3]
    caplog.clear()  # the first run's lines are captured too when app.* is already at INFO (whole-suite order)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[7])  # stale upto=0
        await _settle(summarizer, cid)
    assert "订单 1000" not in seen[1] and "订单 1001" not in seen[1]
    assert "订单 1002" in seen[1] and "订单 1003" in seen[1]
    segs = await _segments(session_factory, cid)
    assert [(s.seq, s.from_msg_id, s.upto_msg_id) for s in segs] == [(1, ids[0], ids[3]), (2, ids[4], ids[7])]
    start = [r.message for r in caplog.records if "summary start" in r.message]
    assert start and f"区间=({ids[3]},{ids[7]}]" in start[0]


async def test_failed_summary_keeps_boundary(session_factory, caplog):
    outcomes = [RuntimeError("boom"), "梗概"]

    async def fake(dialogue, background):
        out = outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    summarizer, convs, cid, ids = await _setup(session_factory, fake)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[3])
        await _settle(summarizer, cid)
    failed = [r.message for r in caplog.records if "summary failed" in r.message]
    assert failed and "reason=RuntimeError" in failed[0] and "latency_ms=" in failed[0]
    assert (await convs.get_anchors(cid)).summary_upto == 0
    assert await _segments(session_factory, cid) == []

    assert summarizer.schedule(cid, 0, ids[3]) is False  # M1 back-off skips the next trigger
    assert summarizer.schedule(cid, 0, ids[3]) is True
    await _settle(summarizer, cid)
    assert (await convs.get_anchors(cid)).summary_upto == ids[3]
    assert len(await _segments(session_factory, cid)) == 1


async def test_too_long_summary_rejected(session_factory, caplog):
    async def fake(dialogue, background):
        assert len(dialogue) > 801  # so only the max_chars rule can reject it, not "shorter than the source"
        return "字" * 801

    summarizer, convs, cid, ids = await _setup(session_factory, fake, turns=14)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[-1])
        await _settle(summarizer, cid)
    assert any("summary failed" in r.message and "reason=too_long" in r.message for r in caplog.records)
    assert await _segments(session_factory, cid) == []
    assert (await convs.get_anchors(cid)).summary_upto == 0


async def test_too_long_summary_compressed_then_stored(session_factory, caplog):
    calls = []

    async def fake(dialogue, background):
        assert len(dialogue) > 900
        return "长" * 900

    async def compress(draft, max_chars):
        calls.append((draft, max_chars))
        return "短" * 300

    summarizer, convs, cid, ids = await _setup(session_factory, fake, turns=14, compress=compress)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[-1])
        await _settle(summarizer, cid)
    assert calls == [("长" * 900, 480)]  # compress aims for 60% of max_chars
    segments = await _segments(session_factory, cid)
    assert [s.content for s in segments] == ["短" * 300]
    assert (await convs.get_anchors(cid)).summary_upto == ids[-1]
    line = next(r.message for r in caplog.records if "summary compress" in r.message)
    assert f"conversation={cid}" in line and "chars_before=900" in line and "chars_after=300" in line
    assert "长" not in line and "短" not in line  # numbers only, never the text
    assert any("summary done" in r.message and "chars=300" in r.message for r in caplog.records)


async def test_compress_still_too_long_rejected(session_factory, caplog):
    async def fake(dialogue, background):
        return "长" * 900

    async def compress(draft, max_chars):
        return "短" * 801

    summarizer, convs, cid, ids = await _setup(session_factory, fake, turns=14, compress=compress)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[-1])
        await _settle(summarizer, cid)
    assert any("summary failed" in r.message and "reason=too_long" in r.message for r in caplog.records)
    assert await _segments(session_factory, cid) == []
    assert (await convs.get_anchors(cid)).summary_upto == 0


async def test_compress_rounds_until_fit(session_factory, caplog):
    calls = []
    outputs = iter(["二" * 850, "三" * 700, "四" * 100])

    async def fake(dialogue, background):
        return "一" * 900

    async def compress(draft, max_chars):
        calls.append(len(draft))
        return next(outputs)

    summarizer, convs, cid, ids = await _setup(session_factory, fake, turns=14, compress=compress)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[-1])
        await _settle(summarizer, cid)
    assert calls == [900, 850]  # each round compresses the latest draft; stops once it fits
    assert [s.content for s in await _segments(session_factory, cid)] == ["三" * 700]
    assert (await convs.get_anchors(cid)).summary_upto == ids[-1]
    lines = [r.message for r in caplog.records if "summary compress" in r.message]
    assert len(lines) == 2
    assert "round=1" in lines[0] and "chars_before=900" in lines[0] and "chars_after=850" in lines[0]
    assert "round=2" in lines[1] and "chars_before=850" in lines[1] and "chars_after=700" in lines[1]
    assert not any(ch in line for line in lines for ch in "一二三")


async def test_compress_targets_sixty_percent_and_accepts_under_max(session_factory, caplog):
    calls = []

    async def fake(dialogue, background):
        return "长" * 900

    async def compress(draft, target_chars):
        calls.append(target_chars)
        return "中" * 700  # over the 480 target but within max_chars=800: accepted, no further round

    summarizer, convs, cid, ids = await _setup(session_factory, fake, turns=14, compress=compress)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[-1])
        await _settle(summarizer, cid)
    assert calls == [480]
    assert [s.content for s in await _segments(session_factory, cid)] == ["中" * 700]
    line = next(r.message for r in caplog.records if "summary compress" in r.message)
    assert "round=1" in line and "target=480" in line and "chars_before=900" in line and "chars_after=700" in line

async def test_compress_gives_up_after_three_rounds(session_factory, caplog):
    calls = []

    async def fake(dialogue, background):
        return "长" * 900

    async def compress(draft, max_chars):
        calls.append(len(draft))
        return "长" * 900

    summarizer, convs, cid, ids = await _setup(session_factory, fake, turns=14, compress=compress)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[-1])
        await _settle(summarizer, cid)
    assert calls == [900, 900, 900]
    assert sum("summary compress" in r.message for r in caplog.records) == 3
    assert any("summary failed" in r.message and "reason=too_long" in r.message for r in caplog.records)
    assert await _segments(session_factory, cid) == []
    assert (await convs.get_anchors(cid)).summary_upto == 0


async def test_short_summary_skips_compress(session_factory, caplog):
    calls = []

    async def fake(dialogue, background):
        return "订单 1000 物流查询"

    async def compress(draft, max_chars):
        calls.append(draft)
        return "x"

    summarizer, _, cid, ids = await _setup(session_factory, fake, compress=compress)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[3])
        await _settle(summarizer, cid)
    assert calls == []
    assert len(await _segments(session_factory, cid)) == 1
    assert not any("summary compress" in r.message for r in caplog.records)


async def test_build_compress_fn_returns_text_and_states_limit():
    seen = []

    class Recording(FakeListChatModel):
        async def _agenerate(self, messages, *a, **k):
            seen.append(messages)
            return await super()._agenerate(messages, *a, **k)

    fn = build_compress_fn(Recording(responses=["压缩稿"]), 5)
    assert await fn("草稿内容", 321) == "压缩稿"
    sent = " ".join(m.content for m in seen[0])
    assert "321" in sent and "草稿内容" in sent


async def test_summary_not_shorter_than_source_rejected(session_factory, caplog):
    async def fake(dialogue, background):
        return dialogue

    summarizer, _, cid, ids = await _setup(session_factory, fake, turns=1)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[1])
        await _settle(summarizer, cid)
    assert any("reason=too_long" in r.message for r in caplog.records)
    assert await _segments(session_factory, cid) == []


async def test_old_segments_passed_as_background_only(session_factory, caplog):
    seen = []

    async def fake(dialogue, background):
        seen.append((dialogue, list(background)))
        return f"第{len(seen)}段梗概"

    summarizer, _, cid, ids = await _setup(session_factory, fake)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[1])
        await _settle(summarizer, cid)
        summarizer.schedule(cid, ids[1], ids[3])
        await _settle(summarizer, cid)
    assert seen[0][1] == []
    assert seen[1][1] == ["第1段梗概"]
    assert "订单 1000" not in seen[1][0]
    assert "订单 1001" in seen[1][0]
    segs = await _segments(session_factory, cid)
    assert [(s.seq, s.from_msg_id, s.upto_msg_id) for s in segs] == [(1, ids[0], ids[1]), (2, ids[2], ids[3])]
    done = [r.message for r in caplog.records if "summary done" in r.message]
    assert len(done) == 2 and "第2段" in done[1] and "chars=" in done[1] and "第2段梗概" not in done[1]


async def test_empty_range_skipped(session_factory, caplog):
    async def fake(dialogue, background):
        raise AssertionError("must not be called")

    summarizer, _, cid, ids = await _setup(session_factory, fake)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, ids[-1], ids[-1] + 5)
        await _settle(summarizer, cid)
    assert any("reason=empty" in r.message for r in caplog.records)


async def test_shutdown_cancels_running_tasks(session_factory):
    started = asyncio.Event()

    async def fake(dialogue, background):
        started.set()
        await asyncio.sleep(30)
        return "梗概"

    summarizer, convs, cid, ids = await _setup(session_factory, fake)
    summarizer.schedule(cid, 0, ids[3])
    await started.wait()
    await asyncio.wait_for(summarizer.shutdown(), timeout=2)
    assert not summarizer.running(cid)
    assert (await convs.get_anchors(cid)).summary_upto == 0


async def test_build_summarize_fn_returns_text():
    fn = build_summarize_fn(FakeListChatModel(responses=["梗概"]), 5, 500)
    assert await fn("用户：你好", ["旧梗概"]) == "梗概"


async def test_build_summarize_fn_times_out():
    class Slow(FakeListChatModel):
        async def _agenerate(self, *a, **k):
            await asyncio.sleep(1)
            return await super()._agenerate(*a, **k)

    fn = build_summarize_fn(Slow(responses=["x"]), 0.05, 500)
    with pytest.raises(asyncio.TimeoutError):
        await fn("d", [])


async def test_empty_summary_logged_as_empty(session_factory, caplog):
    async def fake(dialogue, background):
        return "   "

    summarizer, convs, cid, ids = await _setup(session_factory, fake)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[3])
        await _settle(summarizer, cid)
    failed = [r.message for r in caplog.records if "summary failed" in r.message]
    assert failed and "reason=empty" in failed[0] and "too_long" not in failed[0]
    assert await _segments(session_factory, cid) == []
    assert (await convs.get_anchors(cid)).summary_upto == 0


async def test_empty_compress_output_logged_as_empty(session_factory, caplog):
    async def fake(dialogue, background):
        return "字" * 801

    async def compress(draft, target_chars):
        return ""

    summarizer, _, cid, ids = await _setup(session_factory, fake, turns=14, compress=compress)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[-1])
        await _settle(summarizer, cid)
    failed = [r.message for r in caplog.records if "summary failed" in r.message]
    assert failed and "reason=empty" in failed[0]
    assert await _segments(session_factory, cid) == []


# --- M1-a: per-segment batch cap (2026-11-20 robustness fix) ---
# One _setup turn is about 80 dialogue chars = ~27 tokens at the default divisor 3.0.


async def test_batch_capped_to_oldest_whole_turns(session_factory, caplog):
    seen = []

    async def fake(dialogue, background):
        seen.append(dialogue)
        return "用户问订单物流"

    summarizer, convs, cid, ids = await _setup(session_factory, fake, batch_max_tokens=60)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[7])
        await _settle(summarizer, cid)
    assert "订单 1000" in seen[0] and "订单 1001" in seen[0] and "订单 1002" not in seen[0]
    segs = await _segments(session_factory, cid)
    assert [(s.from_msg_id, s.upto_msg_id) for s in segs] == [(ids[0], ids[3])]
    assert (await convs.get_anchors(cid)).summary_upto == ids[3]
    assert any("summary start" in r.message and "capped=1" in r.message for r in caplog.records)


async def test_single_turn_over_cap_still_summarized(session_factory):
    async def fake(dialogue, background):
        return "梗概"

    summarizer, convs, cid, ids = await _setup(session_factory, fake, batch_max_tokens=1)
    summarizer.schedule(cid, 0, ids[7])
    await _settle(summarizer, cid)
    assert (await convs.get_anchors(cid)).summary_upto == ids[1]


async def test_batch_under_cap_uses_layer1_from(session_factory, caplog):
    async def fake(dialogue, background):
        return "梗概"

    summarizer, convs, cid, ids = await _setup(session_factory, fake)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        summarizer.schedule(cid, 0, ids[7])
        await _settle(summarizer, cid)
    assert (await convs.get_anchors(cid)).summary_upto == ids[7]
    assert any("summary start" in r.message and "capped=0" in r.message for r in caplog.records)


async def test_capped_batch_continues_from_cut(session_factory):
    seen = []

    async def fake(dialogue, background):
        seen.append(dialogue)
        return f"第{len(seen)}段"

    summarizer, convs, cid, ids = await _setup(session_factory, fake, batch_max_tokens=60)
    summarizer.schedule(cid, 0, ids[7])
    await _settle(summarizer, cid)
    summarizer.schedule(cid, 0, ids[7])  # stale caller anchor, as prepare_context may pass
    await _settle(summarizer, cid)
    assert "订单 1002" in seen[1] and "订单 1003" in seen[1] and "订单 1001" not in seen[1]
    segs = await _segments(session_factory, cid)
    assert [(s.from_msg_id, s.upto_msg_id) for s in segs] == [(ids[0], ids[3]), (ids[4], ids[7])]


def test_cap_batch_leading_non_user_rows_join_first_turn():
    rows = [(1, "assistant", "旧回复"), (2, "user", "问" * 30), (3, "assistant", "答" * 30), (4, "user", "再问"), (5, "assistant", "再答")]
    kept, capped = cap_batch(rows, max_tokens=1)
    assert kept == rows[:3] and capped is True
    kept, capped = cap_batch(rows, max_tokens=10_000)
    assert kept == rows and capped is False


# --- M1-b: back-off after consecutive failures (2026-11-20 robustness fix) ---


async def _attempts(summarizer, cid, layer1_from, n):
    """Schedule n times, settling after each; return the list of schedule() results."""
    out = []
    for _ in range(n):
        out.append(summarizer.schedule(cid, 0, layer1_from))
        await _settle(summarizer, cid)
    return out


async def test_failure_backs_off_exponentially(session_factory, caplog):
    calls = []

    async def fake(dialogue, background):
        calls.append(1)
        return ""  # empty -> rejected

    summarizer, _, cid, ids = await _setup(session_factory, fake)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        results = await _attempts(summarizer, cid, ids[7], 1 + 1 + 1 + 2 + 1 + 4 + 1)
    # run, skip 1, run, skip 2, run, skip 4, run
    assert results == [True, False, True, False, False, True, False, False, False, False, True]
    assert len(calls) == 4
    assert summarizer.backoff_remaining(cid) == 8
    assert sum("reason=backoff" in r.message for r in caplog.records) == 7


async def test_backoff_capped_at_eight(session_factory):
    async def fake(dialogue, background):
        return ""

    summarizer, _, cid, ids = await _setup(session_factory, fake)
    await _attempts(summarizer, cid, ids[7], 1 + 1 + 1 + 2 + 1 + 4 + 1 + 8 + 1)  # 5 failures
    assert summarizer.backoff_remaining(cid) == 8


async def test_success_resets_backoff(session_factory):
    outcomes = ["", "", "梗概"]

    async def fake(dialogue, background):
        return outcomes.pop(0)

    summarizer, convs, cid, ids = await _setup(session_factory, fake)
    results = await _attempts(summarizer, cid, ids[7], 1 + 1 + 1 + 2 + 1)
    assert results[-1] is True and summarizer.backoff_remaining(cid) == 0
    assert (await convs.get_anchors(cid)).summary_upto == ids[7]


async def test_exception_counts_as_failure(session_factory):
    async def fake(dialogue, background):
        raise asyncio.TimeoutError()

    summarizer, _, cid, ids = await _setup(session_factory, fake)
    await _attempts(summarizer, cid, ids[7], 1)
    assert summarizer.backoff_remaining(cid) == 1
    assert summarizer.schedule(cid, 0, ids[7]) is False


async def test_running_does_not_consume_backoff(session_factory):
    gate = asyncio.Event()

    async def fake(dialogue, background):
        await gate.wait()
        return ""

    summarizer, _, cid, ids = await _setup(session_factory, fake)
    assert summarizer.schedule(cid, 0, ids[7]) is True
    assert summarizer.schedule(cid, 0, ids[7]) is False  # running
    gate.set()
    await _settle(summarizer, cid)
    assert summarizer.backoff_remaining(cid) == 1
