import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.memory import layers
from app.memory.layers import (
    LegacyThreadError,
    Turn,
    assign_layers,
    layer2_overflow_trim,
    plan_demotion,
    render_layer2,
    split_turns,
)
from app.repositories.conversations import Anchors


def _h(i, text="q"):
    return HumanMessage(text, id=str(i))


def _a(i, text="a"):
    return AIMessage(text, id=str(i))


def _tool_step(call_id, name, result, uid):
    ai = AIMessage("", tool_calls=[{"name": name, "args": {}, "id": call_id}], id=f"uuid-{uid}")
    tm = ToolMessage(result, tool_call_id=call_id, name=name, id=f"uuid-t{uid}")
    return [ai, tm]


def test_split_turns_groups_tool_steps():
    msgs = [_h(1), *_tool_step("c1", "query_order", "{}", 1), _a(2), _h(3), _a(4)]
    turns = split_turns(msgs)
    assert [(t.key, t.last_id) for t in turns] == [(1, 2), (3, 4)]
    assert len(turns[0].messages) == 4


def test_button_reply_joins_previous_turn():
    msgs = [_h(1), _a(2), _h(3), _a(4), _a(5, "ticket created")]
    turns = split_turns(msgs)
    assert [(t.key, t.last_id) for t in turns] == [(1, 2), (3, 5)]
    assert turns[1].messages[-1].content == "ticket created"


def test_split_turns_rejects_legacy_ids():
    with pytest.raises(LegacyThreadError, match="ctx-reset"):
        split_turns([HumanMessage("hi", id="3f2a-uuid"), AIMessage("yo", id="4")])


def test_assign_layers_by_turn_key():
    turns = [Turn(1, 4, []), Turn(5, 8, []), Turn(9, 12, [])]
    l2, l1 = assign_layers(turns, Anchors(summary=None, summary_upto=4, layer1_from=8))
    assert [t.key for t in l2] == [5]
    assert [t.key for t in l1] == [9]


def test_render_layer2_rules():
    long60 = "字" * 60
    long61 = "字" * 61
    small = '{"ok": true}'
    big = json.dumps({"ok": True, "data": "x" * 2000})
    turn = Turn(
        1,
        9,
        [
            _h(1, "原文 user text"),
            *_tool_step("c1", "get_a", small, 1),
            *_tool_step("c2", "query_order", big, 2),
            _a(2, long61),
            _h(3, "second"),
            _a(4, long60),
        ],
    )
    out = render_layer2([turn], reply_chars=60, tool_inline_tokens=80)
    assert out[0].content == "原文 user text"
    # small group verbatim
    assert out[1].tool_calls and out[2].content == small
    # big group replaced by one marker line
    marker = out[3]
    assert isinstance(marker, AIMessage) and not marker.tool_calls
    assert marker.content.startswith("[tool query_order → ok, ~")
    assert marker.content.endswith(" tokens omitted]")
    assert out[4].content == "字" * 60 + "…"
    assert out[5].content == "second"
    assert out[6].content == long60


def test_render_layer2_keeps_visible_text_of_a_marker_step():
    # The reply the user saw can sit on the step that calls a tool; replacing the step by a marker must not drop it.
    big = json.dumps({"ok": True, "data": "x" * 2000})
    ai = AIMessage("说" * 70, tool_calls=[{"name": "query_order", "args": {}, "id": "c1"}], id="uuid-1")
    tm = ToolMessage(big, tool_call_id="c1", name="query_order", id="uuid-t1")
    turn = Turn(1, 2, [_h(1), ai, tm, _a(2, "closing")])
    out = render_layer2([turn], reply_chars=60, tool_inline_tokens=80)
    assert [m.content for m in out[1:]] == [
        "说" * 60 + "…",
        out[2].content,
        "closing",
    ]
    assert out[2].content.startswith("[tool query_order → ok")
    assert not out[1].tool_calls


def test_render_layer2_failed_marker():
    big = json.dumps({"ok": False, "error": "e" * 2000})
    turn = Turn(1, 2, [_h(1), *_tool_step("c1", "refund", big, 1), _a(2)])
    out = render_layer2([turn], reply_chars=60, tool_inline_tokens=80)
    assert "→ failed," in out[1].content


def test_render_layer2_is_deterministic():
    big = json.dumps({"ok": True, "data": "x" * 2000})
    turn = Turn(1, 2, [_h(1), *_tool_step("c1", "q", big, 1), _a(2, "字" * 100)])
    assert render_layer2([turn], reply_chars=60, tool_inline_tokens=80) == render_layer2(
        [turn], reply_chars=60, tool_inline_tokens=80
    )


def _fake_count(messages):
    return sum(len(m.content) for m in messages)


def _turn(key, size=100):
    return Turn(key, key + 1, [HumanMessage("h" * (size // 2)), AIMessage("a" * (size // 2))])


def test_plan_demotion_minimal_batch(monkeypatch):
    monkeypatch.setattr(layers, "count_tokens", _fake_count)
    turns = [_turn(1), _turn(3), _turn(5)]
    assert plan_demotion(turns, 220) == 2
    assert plan_demotion(turns, 1000) is None


def test_single_oversized_turn_not_demoted(monkeypatch):
    monkeypatch.setattr(layers, "count_tokens", _fake_count)
    assert plan_demotion([_turn(1, 1000)], 100) is None


def test_overflow_trim_drops_oldest_whole_turns(monkeypatch):
    monkeypatch.setattr(layers, "count_tokens", _fake_count)
    rendered = [m for t in [_turn(1), _turn(3), _turn(5)] for m in t.messages]
    out = layer2_overflow_trim(rendered, 250)
    assert out == rendered[2:]
    assert isinstance(out[0], HumanMessage)
