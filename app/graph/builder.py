"""Main workflow graph: hard-coded routing skeleton with the ReAct agent subgraph as one node (spec 5.2)."""

from dataclasses import dataclass

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.graph import nodes
from app.graph.intent import Classifier
from app.graph.resolve import Resolver
from app.graph.state import TurnState, route_by_intent
from app.knowledge.pipeline import RetrievalPipeline
from app.repositories.messages import MessageRepository


@dataclass
class GraphDeps:
    resolver: Resolver
    history_turns: int
    classifier: Classifier
    pipeline: RetrievalPipeline
    agent: CompiledStateGraph
    messages: MessageRepository
    shop_name: str
    agent_name: str


def _by_gate(state: TurnState) -> str:
    return state["gate"] or "weak"


def build_graph(deps: GraphDeps, checkpointer: BaseCheckpointSaver | None) -> CompiledStateGraph:
    graph = StateGraph(TurnState)
    graph.add_node("resolve_reference", nodes.make_resolve_reference(deps.resolver, deps.history_turns))
    graph.add_node("classify_intent", nodes.make_classify_intent(deps.classifier))
    graph.add_node("route", nodes.route)
    graph.add_node("retrieve", nodes.make_retrieve(deps.pipeline))
    graph.add_node("confidence_gate", nodes.make_confidence_gate(deps.pipeline))
    # Shared state schema: the compiled subgraph reads and writes the parent's channels directly.
    graph.add_node("agent", deps.agent)
    graph.add_node("escalate", nodes.escalate)
    graph.add_node("fallback_script", nodes.make_fallback_script(deps.shop_name, deps.agent_name))
    graph.add_node("fallback_reply", nodes.fallback_reply)
    graph.add_node("log_turn", nodes.make_log_turn(deps.messages))

    graph.add_edge(START, "resolve_reference")
    graph.add_edge("resolve_reference", "classify_intent")
    graph.add_edge("classify_intent", "route")
    graph.add_conditional_edges(
        "route",
        route_by_intent,
        {
            "knowledge": "retrieve",
            # Interim: the refund subflow replaces this with the ch05 knowledge path in the refund-flow task.
            "refund_flow": "retrieve",
            "business": "agent",
            "escalate": "escalate",
            "fallback_script": "fallback_script",
        },
    )
    graph.add_edge("retrieve", "confidence_gate")
    graph.add_conditional_edges("confidence_gate", _by_gate, {"strong": "agent", "weak": "fallback_reply"})
    for node in ("agent", "escalate", "fallback_script", "fallback_reply"):
        graph.add_edge(node, "log_turn")
    graph.add_edge("log_turn", END)
    return graph.compile(checkpointer=checkpointer)
