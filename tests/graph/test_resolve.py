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


async def test_resolver_success():
    model = FakeStructuredModel(ResolveResult(standard_question=f"  {FULL} "))
    resolve = build_resolver(model, "function_calling", timeout=5)
    assert await resolve(QUESTION, WINDOW) == (FULL, None)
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
    assert await resolve(QUESTION, WINDOW) == (QUESTION, error)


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
            return SimpleNamespace(status="low_confidence", items=[], standard_question="s", top_score=None)

    await make_retrieve(Pipeline())(_retrieve_state(resolve_error))
    assert seen == [("resolved", {"rewrite": rewrite})]


async def test_resolve_node_passes_history_window():
    messages = [HumanMessage("order 1003?"), AIMessage("It has a Smart Watch S2 [1]."), HumanMessage("old"), AIMessage("a")]
    received = []

    async def resolver(message, window):
        received.append((message, window))
        return FULL, None

    state = {"messages": messages, **turn_input(1, "u1", QUESTION)}
    out = await make_resolve_reference(resolver, 3)(state)
    assert received == [(QUESTION, history_window(messages, 3))]
    assert out["resolved_message"] == FULL and out["resolve_error"] is None
    assert out["history_window"] == received[0][1]
    assert out["messages"] == messages


async def test_resolve_node_first_turn_has_empty_history():
    async def resolver(message, window):
        return message, "TimeoutError"

    out = await make_resolve_reference(resolver, 3)(turn_input(1, "u1", QUESTION))
    assert out["history_window"] == [] and out["messages"] == []
    assert out["resolved_message"] == QUESTION and out["resolve_error"] == "TimeoutError"
