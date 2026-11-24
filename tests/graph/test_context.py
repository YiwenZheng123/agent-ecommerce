"""prepare_context: layer split, synchronous demotion, non-blocking summary trigger, fallback trim, history_ctx
(ch07 spec 6.2, 9, 14)."""

import asyncio
import logging

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.graph.context import make_prepare_context
from app.graph.state import turn_input
from app.memory.layers import LegacyThreadError
from app.memory.tokens import count_tokens
from app.repositories.conversations import ConversationRepository
from app.repositories.summaries import SummaryRepository
from tests.graph.helpers import BIG_BUDGET_TOKENS, FakeSummarizer, make_budget

CTX_LOGGER = "app.context"
REPLY_CHARS, TOOL_INLINE = 60, 80


def make_turns(n: int, first: int = 1) -> list[BaseMessage]:
    """n turns of (user, final reply); turn i has ids 2i-1 / 2i. Replies stay under REPLY_CHARS (no truncation)."""
    out: list[BaseMessage] = []
    for i in range(first, first + n):
        out += [
            HumanMessage(f"第{i}轮问题：订单 100{i} 到哪了" + "问" * 20, id=str(2 * i - 1)),
            AIMessage(f"第{i}轮答复：运输中" + "答" * 20, id=str(2 * i)),
        ]
    return out


def ids(messages: list[BaseMessage]) -> list[str]:
    return [m.id for m in messages]


async def setup(session_factory, *, layer1_from: int = 0):
    convs = ConversationRepository(session_factory)
    cid = await convs.create("u1")
    if layer1_from:
        await convs.set_layer1_from(cid, layer1_from)
    return convs, cid


async def run_node(convs, summarizer, budget, cid, messages, user_message="现在呢"):
    node = make_prepare_context(convs, summarizer, budget, reply_chars=REPLY_CHARS, tool_inline_tokens=TOOL_INLINE)
    state = {**turn_input(cid, "u1", user_message), "messages": messages}
    return await node(state)


async def test_no_demotion_no_summary_when_within_budget(session_factory, caplog):
    caplog.set_level(logging.INFO)
    convs, cid = await setup(session_factory)
    summarizer = FakeSummarizer()
    messages = make_turns(10)
    out = await run_node(convs, summarizer, make_budget(BIG_BUDGET_TOKENS, BIG_BUDGET_TOKENS), cid, messages)
    context = out["context"]
    assert (await convs.get_anchors(cid)).layer1_from == 0
    assert summarizer.calls == []
    assert "层1 降级" not in caplog.text and "summary trigger" not in caplog.text
    assert ids(context["layer1"]) == ids(messages) and context["layer2"] == []
    assert context["layer1_tokens"] == count_tokens(messages) and context["layer2_tokens"] == 0
    assert context["summary"] is None and context["summary_upto"] == 0 and context["layer1_from"] == 0
    assert out["trace"] == ["prepare_context"] and "messages" not in out


async def test_demotes_oldest_turns_and_persists_anchor(session_factory, caplog):
    caplog.set_level(logging.INFO)
    convs, cid = await setup(session_factory)
    summarizer = FakeSummarizer()
    messages = make_turns(4)
    per_turn = count_tokens(messages[:2])
    budget = make_budget(2 * per_turn + per_turn // 2, BIG_BUDGET_TOKENS)
    out = await run_node(convs, summarizer, budget, cid, messages)
    context = out["context"]
    assert "层1 降级 0→4 轮数=2" in caplog.text
    assert f"层1 {count_tokens(messages)}→{count_tokens(messages[4:])} token 预算={budget.layer1}" in caplog.text
    assert (await convs.get_anchors(cid)).layer1_from == 4
    assert ids(context["layer1"]) == ["5", "6", "7", "8"]
    assert ids(context["layer2"]) == ["1", "2", "3", "4"]
    assert context["layer1_from"] == 4 and context["layer1_tokens"] <= budget.layer1
    assert summarizer.calls == []
    # No user text outside app.context.
    assert all("订单" not in r.getMessage() for r in caplog.records if r.name != CTX_LOGGER)


async def test_never_demotes_when_layer1_fits(session_factory, caplog):
    caplog.set_level(logging.INFO)
    convs, cid = await setup(session_factory)
    messages = make_turns(2)
    out = await run_node(convs, FakeSummarizer(), make_budget(count_tokens(messages), BIG_BUDGET_TOKENS), cid, messages)
    assert "层1 降级" not in caplog.text and ids(out["context"]["layer1"]) == ids(messages)


def oversized_turn(i: int) -> list[BaseMessage]:
    """Turn i (ids 2i-1 / 2i) whose reply alone is far over a small layer-1 budget."""
    return [HumanMessage(f"第{i}轮问题", id=str(2 * i - 1)), AIMessage("长" * 3000, id=str(2 * i))]


async def test_single_oversized_turn_not_demoted(session_factory, caplog):
    """Review Focus 2: one previous turn alone exceeds layer 1. The current turn is not in `messages`, so the
    whole previous turn moves to layer 2 and the anchor stops exactly at its last id (the current turn's user
    message, persisted later by log_turn, gets a larger id and stays in layer 1)."""
    caplog.set_level(logging.INFO)
    convs, cid = await setup(session_factory)
    messages = oversized_turn(1)
    budget = make_budget(count_tokens(messages) // 4, BIG_BUDGET_TOKENS)
    out = await asyncio.wait_for(run_node(convs, FakeSummarizer(), budget, cid, messages), timeout=5)
    context = out["context"]
    anchor = (await convs.get_anchors(cid)).layer1_from
    assert anchor == 2 == context["layer1_from"]
    assert anchor <= max(int(m.id) for m in messages)
    assert context["layer1"] == [] and context["layer1_tokens"] == 0
    assert [m.id for m in context["layer2"]] == ["1", "2"]
    assert "层1 降级 0→2 轮数=1" in caplog.text


async def test_only_newest_oversized_moves_anchor_no_further_than_needed(session_factory, caplog):
    caplog.set_level(logging.INFO)
    convs, cid = await setup(session_factory)
    messages = [*make_turns(1), *oversized_turn(2)]
    budget = make_budget(count_tokens(messages[2:]) // 4, BIG_BUDGET_TOKENS)
    out = await asyncio.wait_for(run_node(convs, FakeSummarizer(), budget, cid, messages), timeout=5)
    context = out["context"]
    # Turn 2 alone is over budget, so both whole turns move, and the anchor stops at turn 2's last id.
    anchor = (await convs.get_anchors(cid)).layer1_from
    assert anchor == 4 == context["layer1_from"] == max(int(m.id) for m in messages)
    assert context["layer1"] == []
    assert ids(context["layer2"])[:2] == ["1", "2"] and context["layer2"][2].id == "3"
    assert "层1 降级 0→4 轮数=2" in caplog.text
    # Next turn: nothing new to demote, the anchor stays put.
    caplog.clear()
    await run_node(convs, FakeSummarizer(), budget, cid, messages)
    assert (await convs.get_anchors(cid)).layer1_from == 4 and "层1 降级" not in caplog.text


async def test_triggers_summary_without_waiting(session_factory, caplog):
    caplog.set_level(logging.INFO)
    convs, cid = await setup(session_factory, layer1_from=6)
    summarizer = FakeSummarizer()
    messages = make_turns(4)
    layer2_tokens = count_tokens(messages[:6])
    budget = make_budget(BIG_BUDGET_TOKENS, layer2_tokens - 1)
    out = await run_node(convs, summarizer, budget, cid, messages)
    context = out["context"]
    assert summarizer.calls == [(cid, 0, 6)]
    assert f"summary trigger 层2 约 {layer2_tokens} token > 预算 {layer2_tokens - 1} 区间=(0,6]" in caplog.text
    # This turn still carries the batch (no waiting for the summary).
    assert ids(context["layer2"]) == ["1", "2", "3", "4", "5", "6"]
    assert context["layer2_tokens"] == layer2_tokens
    assert "层2 兜底裁剪" not in caplog.text


async def test_layer2_fallback_trim_when_summary_lags(session_factory, caplog):
    caplog.set_level(logging.INFO)
    convs, cid = await setup(session_factory, layer1_from=6)
    summarizer = FakeSummarizer()
    messages = make_turns(4)
    layer2_tokens = count_tokens(messages[:6])
    budget = make_budget(BIG_BUDGET_TOKENS, layer2_tokens // 3)
    state_messages = list(messages)
    out = await run_node(convs, summarizer, budget, cid, state_messages)
    context = out["context"]
    assert summarizer.calls == [(cid, 0, 6)]
    assert context["layer2_tokens"] <= 2 * budget.layer2
    assert f"层2 兜底裁剪 {layer2_tokens}→{context['layer2_tokens']} token" in caplog.text
    # Oldest whole turns dropped from the copy only.
    assert context["layer2"] and isinstance(context["layer2"][0], HumanMessage)
    assert ids(messages[:6])[-len(context["layer2"]) :] == ids(context["layer2"])
    anchors = await convs.get_anchors(cid)
    assert (anchors.summary_upto, anchors.layer1_from) == (0, 6)
    assert state_messages == messages and "messages" not in out
    assert context["layer1_from"] == 6 and ids(context["layer1"]) == ["7", "8"]


async def test_summary_lands_mid_turn_next_turn_consistent(session_factory):
    convs, cid = await setup(session_factory, layer1_from=6)
    summarizer = FakeSummarizer()
    messages = make_turns(4)
    budget = make_budget(BIG_BUDGET_TOKENS, count_tokens(messages[:6]) - 1)
    first = (await run_node(convs, summarizer, budget, cid, messages))["context"]
    assert summarizer.calls == [(cid, 0, 6)]
    assert ids(first["layer2"]) == ["1", "2", "3", "4", "5", "6"]
    # The background summary lands after this turn's prepare_context.
    seq = await SummaryRepository(session_factory).append_segment(
        cid, from_msg_id=1, upto_msg_id=6, content="用户问过订单 1001-1003 的物流", inject_segments=3, inject_max_tokens=600
    )
    assert seq == 1
    messages = messages + make_turns(1, first=5)
    second = (await run_node(convs, summarizer, budget, cid, messages))["context"]
    assert second["summary"] == "用户问过订单 1001-1003 的物流"
    assert (second["summary_upto"], second["layer1_from"]) == (6, 6)
    assert second["layer2"] == []
    user_ids = {int(m.id) for m in messages if isinstance(m, HumanMessage)}
    summarized = {k for k in user_ids if k <= second["summary_upto"]}
    in_layer2 = {int(m.id) for m in second["layer2"] if isinstance(m, HumanMessage)}
    in_layer1 = {int(m.id) for m in second["layer1"] if isinstance(m, HumanMessage)}
    assert summarized | in_layer2 | in_layer1 == user_ids
    assert not (summarized & in_layer2) and not (summarized & in_layer1) and not (in_layer2 & in_layer1)


async def test_legacy_thread_raises_with_reset_hint(session_factory, caplog):
    convs, cid = await setup(session_factory)
    legacy = [HumanMessage("hi", id="0b5e-uuid"), AIMessage("hello", id="c0ffee")]
    with pytest.raises(LegacyThreadError):
        await run_node(convs, FakeSummarizer(), make_budget(100, 100), cid, legacy)
    assert "make ctx-reset" in caplog.text


async def test_history_ctx_format(session_factory, caplog):
    caplog.set_level(logging.INFO, logger=CTX_LOGGER)
    convs, cid = await setup(session_factory, layer1_from=2)
    messages = make_turns(2)
    out = await run_node(convs, FakeSummarizer(), make_budget(BIG_BUDGET_TOKENS, BIG_BUDGET_TOKENS), cid, messages)
    records = [r for r in caplog.records if r.name == CTX_LOGGER]
    assert len(records) == 1
    lines = records[0].getMessage().splitlines()
    tokens = out["context"]["layer2_tokens"] + out["context"]["layer1_tokens"]
    assert lines[0] == f"history_ctx conversation={cid} summary_chars=0 window_msgs=4 tokens≈{tokens}"
    # ch09: shape only — role and token count per message, never the text.
    assert lines[1] == f"  [user] ({count_tokens([messages[0]])} tokens)"
    assert lines[2] == f"  [assistant] ({count_tokens([messages[1]])} tokens)"
    assert len(lines) == 5
    assert not any(m.content in records[0].getMessage() for m in messages)


async def test_history_ctx_logged_every_turn_including_chitchat(seeded_session_factory, caplog, tmp_path):
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    from tests.graph.test_runner import RecordingClassifier, make_runner, new_conversation, run

    caplog.set_level(logging.INFO)
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "ctx.sqlite")) as saver:
        runner, _ = await make_runner(seeded_session_factory, saver, classifier=RecordingClassifier("chitchat"))
        cid = await new_conversation(seeded_session_factory)
        await run(runner, cid, "你好呀")
        await run(runner, cid, "在吗")
    records = [r.getMessage() for r in caplog.records if r.name == CTX_LOGGER]
    assert len(records) == 2 and all(r.startswith(f"history_ctx conversation={cid} ") for r in records)
    assert "window_msgs=0" in records[0]
    assert "window_msgs=2" in records[1] and "  [user] (" in records[1]
    assert not any("你好呀" in r for r in records)
    # User text stays out of every other logger.
    assert all("你好呀" not in r.getMessage() for r in caplog.records if r.name != CTX_LOGGER)


async def test_resume_does_not_rerun_prepare_context(seeded_session_factory):
    from tests.fakes import ToolScriptedChatModel
    from tests.graph.helpers import collect
    from tests.graph.test_refund_flow import NO_ORDER, WITH_ORDER, after_sales_classifier, make_graph, resume, text

    summarizer = FakeSummarizer()
    # Tiny budgets: the earlier turn is demoted and layer 2 overflows, so the paused turn schedules a summary.
    model = ToolScriptedChatModel(responses=[text("First answer"), text("Second answer")])
    graph, _ = await make_graph(
        seeded_session_factory, model=model, summarizer=summarizer, budget=make_budget(1, 1), classifier=after_sales_classifier
    )
    cid = await ConversationRepository(seeded_session_factory).create("u1")
    config = {"configurable": {"thread_id": str(cid)}}
    _, first = await collect(graph, turn_input(cid, "u1", WITH_ORDER), config)
    assert first["trace"][-1] == "log_turn" and summarizer.calls == []  # no history on the first turn

    _, state = await collect(graph, turn_input(cid, "u1", NO_ORDER), config)
    assert (await graph.aget_state(config)).next == ("pick_order",)
    assert state["trace"].count("prepare_context") == 1
    assert len(summarizer.calls) == 1
    _, state = await resume(graph, config, "1003")
    assert state["trace"].count("prepare_context") == 1
    assert state["trace"][-1] == "log_turn"
    assert len(summarizer.calls) == 1


async def test_layer2_citation_markers_removed_before_truncation(session_factory, seeded_session_factory):
    """ch05 regression guard (final review I2): earlier answers reach the model without their [n] markers in layer 2
    too, including a marker the 60-char cut would otherwise split into a dangling "[1"."""
    import json

    from langchain_core.messages import ToolMessage

    from tests.fakes import ToolScriptedChatModel
    from tests.graph.test_agent import collect, make_graph, make_state, text

    convs, cid = await setup(session_factory, layer1_from=4)
    faq_call = AIMessage("", tool_calls=[{"id": "f1", "name": "query_faq", "args": {"question": "q"}, "type": "tool_call"}])
    faq_result = ToolMessage(json.dumps({"ok": True, "items": [{"n": 1, "answer": "30 days."}]}), tool_call_id="f1")
    half_cut = "A" * 57 + " [1] and more text after the cut"  # text[:60] would end in " [1"
    messages = [
        HumanMessage("return window?", id="1"),
        faq_call,
        faq_result,
        AIMessage("It is 30 days [1][2].", id="2"),
        HumanMessage("and refunds?", id="3"),
        AIMessage(half_cut, id="4"),
        HumanMessage("thanks", id="5"),
        AIMessage("You're welcome.", id="6"),
    ]
    out = await run_node(convs, FakeSummarizer(), make_budget(BIG_BUDGET_TOKENS, BIG_BUDGET_TOKENS), cid, messages)
    layer2 = out["context"]["layer2"]
    assert [m.content for m in layer2 if isinstance(m, AIMessage) and not m.tool_calls] == [
        "It is 30 days.",
        "A" * 57 + " an…",  # marker removed first, then the 60-char cut
    ]
    tool_seen = next(m for m in layer2 if isinstance(m, ToolMessage))
    assert json.loads(tool_seen.content)["items"][0] == {"ref": 1, "answer": "30 days."}
    assert messages[3].content == "It is 30 days [1][2]."  # State itself is untouched

    model = ToolScriptedChatModel(responses=[text("Hi")])
    await collect(make_graph(model, seeded_session_factory), make_state("hi", context=out["context"]))
    sent = "\n".join(str(m.content) for m in model.seen_inputs[0][1:])
    assert "[1" not in sent and "[2" not in sent


async def test_pre_ch07_rows_below_checkpoint_never_summarized(session_factory, caplog):
    """After `make ctx-reset` the checkpoint is empty but MySQL keeps the old rows (spec 3.5): context starts from
    zero, so the first summary batch starts at the first checkpointed turn, not at message 0 (final review M2)."""
    from app.memory.summarizer import Summarizer
    from app.repositories.messages import MessageRepository

    caplog.set_level(logging.INFO)
    convs, cid = await setup(session_factory)
    msgs = MessageRepository(session_factory)
    await msgs.append_turn(cid, [HumanMessage("旧会话：订单 9999 的问题"), AIMessage("旧答复：已处理 9999")])
    messages = []
    for i in range(1, 5):
        turn = [HumanMessage(f"第{i}轮问题：订单 100{i} 到哪了" + "问" * 20), AIMessage(f"第{i}轮答复：运输中" + "答" * 20)]
        row_ids = (await msgs.append_turn(cid, turn)).messages
        messages += [m.model_copy(update={"id": str(row_ids[k])}) for k, m in enumerate(turn)]
    first_key = int(messages[0].id)
    assert first_key > 2  # old rows sit below the checkpoint's first turn
    await convs.set_layer1_from(cid, int(messages[5].id))

    seen = []

    async def fake(dialogue, background):
        seen.append(dialogue)
        return "梗概"

    summarizer = Summarizer(
        fake, msgs, convs, SummaryRepository(session_factory), max_chars=800, inject_segments=3, inject_max_tokens=600,
        batch_max_tokens=1_000_000,
    )
    budget = make_budget(BIG_BUDGET_TOKENS, count_tokens(messages[:6]) - 1)
    await run_node(convs, summarizer, budget, cid, messages)
    while summarizer.running(cid):
        await asyncio.sleep(0.01)
    assert f"区间=({first_key - 1},{messages[5].id}]" in caplog.text  # the trigger line
    assert len(seen) == 1 and "9999" not in seen[0] and "订单 1001" in seen[0]
    async with session_factory() as session:
        from sqlalchemy import select

        from app.db.models import ConversationSummary

        seg = (await session.execute(select(ConversationSummary))).scalar_one()
    assert (seg.from_msg_id, seg.upto_msg_id) == (first_key, int(messages[5].id))
