from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.graph.nodes import make_resolve_reference, make_retrieve
from app.graph.resolve import ResolveResult, build_resolver, format_history, history_window
from app.graph.state import turn_input
from tests.knowledge.test_query import FakeStructuredModel

QUESTION = "这个能退吗"
FULL = "Can the Smart Watch S2 from order 1003 be returned?"
WINDOW = [
    {"role": "user", "text": "order 1003?"},
    {"role": "assistant", "text": "It has a Smart Watch S2."},
]


def test_history_window_skips_tool_messages_and_strips_markers():
    messages = [
        HumanMessage("order 1003?"),
        AIMessage("", tool_calls=[{"id": "c1", "name": "query_order", "args": {"order_id": "1003"}}]),
        ToolMessage('{"found": true}', tool_call_id="c1"),
        AIMessage("It has a Smart Watch S2 [1]."),
    ]
    assert history_window(messages, 3) == WINDOW


def test_history_window_keeps_text_written_on_tool_calling_steps():
    # The agent writes its visible reply on the step that calls offer_human_options, then closes with one line:
    # the customer saw both, so the resolver / classifier must too (same join as append_turn).
    messages = [
        HumanMessage("my order 1009 arrived broken"),
        AIMessage(
            "Sorry about order 1009 [1]. I can pass you to a colleague or open a ticket.",
            tool_calls=[{"id": "c1", "name": "offer_human_options", "args": {}}],
        ),
        ToolMessage('{"ok": true}', tool_call_id="c1"),
        AIMessage("You can choose an option below."),
        HumanMessage("the first one"),
    ]
    assert history_window(messages, 3) == [
        {"role": "user", "text": "my order 1009 arrived broken"},
        {
            "role": "assistant",
            "text": "Sorry about order 1009. I can pass you to a colleague or open a ticket.\n\n"
            "You can choose an option below.",
        },
        {"role": "user", "text": "the first one"},
    ]


def test_history_window_keeps_step_text_when_turn_has_no_closing_reply():
    messages = [
        HumanMessage("q1"),
        AIMessage("Checking that for you.", tool_calls=[{"id": "c1", "name": "query_order", "args": {}}]),
        ToolMessage("{}", tool_call_id="c1"),
        HumanMessage("q2"),
    ]
    assert history_window(messages, 3) == [
        {"role": "user", "text": "q1"},
        {"role": "assistant", "text": "Checking that for you."},
        {"role": "user", "text": "q2"},
    ]


def test_history_window_keeps_last_n_turns():
    messages = []
    for i in range(1, 6):
        messages += [HumanMessage(f"q{i}"), AIMessage(f"a{i}")]
    window = history_window(messages, 3)
    assert [w["text"] for w in window] == ["q3", "a3", "q4", "a4", "q5", "a5"]


def test_history_window_truncates_each_message():
    window = history_window([HumanMessage("x" * 600), AIMessage("y" * 600)], 3)
    assert [len(w["text"]) for w in window] == [500, 500]


def test_format_history():
    assert format_history(WINDOW) == "Customer: order 1003?\nAssistant: It has a Smart Watch S2."
    assert format_history([]) == "(no earlier messages)"


def test_format_history_prepends_summary_line():
    summary = "用户先问过订单 1001 的物流"
    assert format_history(WINDOW, summary) == (
        f"Earlier summary: {summary}\nCustomer: order 1003?\nAssistant: It has a Smart Watch S2."
    )
    assert format_history([], summary) == f"Earlier summary: {summary}"
    assert format_history(WINDOW, None) == format_history(WINDOW)
    assert format_history(WINDOW, "") == format_history(WINDOW)


async def test_resolver_success():
    model = FakeStructuredModel(ResolveResult(standard_question=f"  {FULL} "))
    resolve = build_resolver(model, "function_calling", timeout=5)
    assert await resolve(QUESTION, format_history(WINDOW)) == (FULL, None)
    assert model.schema is ResolveResult and model.method == "function_calling"
    assert QUESTION in model.seen[0] and "Smart Watch S2" in model.seen[0]


@pytest.mark.parametrize(
    ("model", "error"),
    [
        (FakeStructuredModel(error=TimeoutError()), "TimeoutError"),
        (FakeStructuredModel(error=RuntimeError("boom")), "RuntimeError"),
        (FakeStructuredModel(ResolveResult(standard_question="x" * 301)), "too_long"),
        (FakeStructuredModel(ResolveResult(standard_question="  ")), "empty"),
    ],
)
async def test_resolver_failure_falls_back(model, error):
    resolve = build_resolver(model, "json_schema", timeout=5)
    assert await resolve(QUESTION, format_history(WINDOW)) == (QUESTION, error)


def _retrieve_state(resolve_error):
    return {
        **turn_input(1, "u1", "raw"),
        "resolved_message": "resolved",
        "resolve_error": resolve_error,
    }


@pytest.mark.parametrize(("resolve_error", "rewrite"), [(None, False), ("TimeoutError", True)])
async def test_retrieve_skips_rewrite_after_resolve(resolve_error, rewrite):
    seen = []

    class Pipeline:
        async def run(self, question, **kwargs):
            seen.append((question, kwargs))
            return SimpleNamespace(status="low_confidence", items=[], standard_question="s", top_score=None, queries=(), confidence=None)

    await make_retrieve(Pipeline(), 5)(_retrieve_state(resolve_error))
    assert seen == [("resolved", {"rewrite": rewrite})]


async def test_resolve_node_passes_history_window():
    messages = [HumanMessage("order 1003?"), AIMessage("It has a Smart Watch S2 [1]."), HumanMessage("old"), AIMessage("a")]
    received = []

    async def resolver(message, window):
        received.append((message, window))
        return FULL, None

    state = {"messages": messages, **turn_input(1, "u1", QUESTION)}
    out = await make_resolve_reference(resolver, 3)(state)
    assert received == [(QUESTION, format_history(history_window(messages, 3)))]
    assert out["resolved_message"] == FULL and out["resolve_error"] is None
    assert out["history_window"] == history_window(messages, 3)
    assert "messages" not in out


async def test_resolve_node_first_turn_has_empty_history():
    async def resolver(message, window):
        return message, "TimeoutError"

    out = await make_resolve_reference(resolver, 3)(turn_input(1, "u1", QUESTION))
    assert out["history_window"] == [] and "messages" not in out
    assert out["resolved_message"] == QUESTION and out["resolve_error"] == "TimeoutError"


def _context(summary, layer2, layer1):
    return {
        "summary": summary,
        "layer2": layer2,
        "layer1": layer1,
        "layer2_tokens": 0,
        "layer1_tokens": 0,
        "summary_upto": 0,
        "layer1_from": 0,
    }


async def test_resolver_sees_order_id_from_summary():
    received = []

    async def resolver(message, history):
        received.append(history)
        return message, None

    layer2 = [HumanMessage("q1", id="3"), AIMessage("a1", id="4")]
    layer1 = [HumanMessage("q2", id="5"), AIMessage("a2", id="6")]
    state = {
        # The raw checkpoint history is ignored once the context is there.
        "messages": [HumanMessage("stale", id="1"), *layer2, *layer1],
        **turn_input(1, "u1", QUESTION),
        "context": _context("用户最开始问的是订单 1003 的退货", layer2, layer1),
    }
    out = await make_resolve_reference(resolver, 3)(state)
    assert received[0].splitlines()[0] == "Earlier summary: 用户最开始问的是订单 1003 的退货"
    assert "1003" in received[0] and "stale" not in received[0]
    assert out["history_window"] == history_window([*layer2, *layer1], 3)


async def test_resolve_window_takes_last_turns_of_layer2_and_layer1():
    received = []

    async def resolver(message, history):
        received.append(history)
        return message, None

    layer2 = [m for i in range(1, 4) for m in (HumanMessage(f"q{i}"), AIMessage(f"a{i}"))]
    layer1 = [HumanMessage("q4"), AIMessage("a4")]
    state = {**turn_input(1, "u1", QUESTION), "context": _context(None, layer2, layer1)}
    out = await make_resolve_reference(resolver, 3)(state)
    assert [w["text"] for w in out["history_window"]] == ["q2", "a2", "q3", "a3", "q4", "a4"]
    assert not received[0].startswith("Earlier summary")


async def test_classify_intent_gets_summary_line():
    from app.graph.intent import IntentDecision
    from app.graph.nodes import make_classify_intent

    seen = []

    async def classifier(message, history):
        seen.append(history)
        return IntentDecision("order", 0.9, None, "large")

    state = {
        **turn_input(1, "u1", QUESTION),
        "resolved_message": FULL,
        "history_window": WINDOW,
        "context": _context("订单 1003", [], []),
    }
    await make_classify_intent(classifier)(state)
    assert seen == [format_history(WINDOW, "订单 1003")]


async def test_extract_order_accepts_order_id_from_summary():
    from app.graph.refund import extract_order

    state = {
        **turn_input(1, "u1", "最开始那个订单能退吗"),
        "resolved_message": "Can order 1003 be returned?",
        "history_window": [],
        "context": _context("用户最开始问的是订单 1003", [], []),
    }
    out = await extract_order(state)
    assert out["order_id"] == "1003"


def test_resolve_prompt_explains_the_earlier_summary_line():
    from app.prompts.resolve import RESOLVE_PROMPT

    system = RESOLVE_PROMPT.messages[0].prompt.template
    assert "Earlier summary:" in system
    assert "oldest part of the conversation" in system and "oldest first" in system
    assert "first" in system and "earliest" in system  # positional references resolve against the summary


def test_resolve_prompt_explains_the_gap_marker():
    from app.prompts.resolve import RESOLVE_PROMPT
    from app.repositories.summaries import SUMMARY_GAP_MARKER

    system = RESOLVE_PROMPT.messages[0].prompt.template
    assert SUMMARY_GAP_MARKER in system
    assert "very start of the conversation" in system
