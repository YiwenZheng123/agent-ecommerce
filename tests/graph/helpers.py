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
