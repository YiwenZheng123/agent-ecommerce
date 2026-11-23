"""Shared graph-test helpers: run a graph and collect its custom stream events plus the final state."""

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.graph.state import TurnState


def wrap_as_node(subgraph: CompiledStateGraph, name: str = "agent") -> CompiledStateGraph:
    """A minimal parent graph whose only node is the compiled subgraph (as the main graph will add it)."""
    parent = StateGraph(TurnState)
    parent.add_node(name, subgraph)
    parent.add_edge(START, name)
    parent.add_edge(name, END)
    return parent.compile()


async def collect(graph: CompiledStateGraph, state: dict, config: dict | None = None) -> tuple[list[dict], dict]:
    """Stream the graph once; return (custom events in order, final top-level state).

    v2 stream parts are dicts {"type", "ns", "data"}; with subgraphs=True, events written inside a
    subgraph arrive with a non-empty "ns". Every custom event is kept, whatever its namespace.
    """
    events: list[dict] = []
    final: dict[str, Any] = {}
    async for part in graph.astream(
        state, config, stream_mode=["custom", "values"], subgraphs=True, version="v2"
    ):
        if part["type"] == "custom":
            events.append(part["data"])
        elif part["type"] == "values" and part["ns"] == ():
            final = part["data"]
    return events, final


def deltas(events: list[dict]) -> str:
    return "".join(e["text"] for e in events if e["type"] == "delta")


def tool_events(events: list[dict]) -> list[dict]:
    return [e for e in events if e["type"] == "tool"]


def kinds(messages: list) -> list[tuple[type, str]]:
    """(message class, content) pairs: compares History without the ids stamped by log_turn."""
    return [(type(m), m.content) for m in messages]


class FakeSummarizer:
    """Records Summarizer.schedule calls; never runs anything."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int, int]] = []

    def running(self, conversation_id: int) -> bool:
        return False

    def schedule(self, conversation_id: int, upto: int, layer1_from: int) -> bool:
        self.calls.append((conversation_id, upto, layer1_from))
        return True


def make_budget(layer1: int, layer2: int) -> "Budget":
    from app.memory.budget import Budget

    history = layer1 + layer2
    return Budget(fixed=0, turn_peak=0, available=history, steady=history, history=history, layer1=layer1, layer2=layer2)


BIG_BUDGET_TOKENS = 1_000_000


def context_deps(session_factory, summarizer=None, budget=None) -> dict:
    """The ch07 GraphDeps fields: real conversation anchors, a recording summarizer, a roomy budget by default."""
    from app.repositories.conversations import ConversationRepository

    return {
        "snapshot_top_n": 5,
        "conversations": ConversationRepository(session_factory),
        "summarizer": summarizer or FakeSummarizer(),
        "budget": budget or make_budget(BIG_BUDGET_TOKENS, BIG_BUDGET_TOKENS),
        "layer2_reply_chars": 60,
        "layer2_tool_inline_tokens": 80,
    }
