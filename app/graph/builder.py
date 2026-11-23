"""Main workflow graph: hard-coded routing skeleton with the ReAct agent subgraph as one node (spec 5.2),
plus the deterministic refund subflow (ch06 spec 6)."""

from dataclasses import dataclass

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.flywheel.service import Flywheel
from app.graph import nodes, refund
from app.graph.context import make_prepare_context
from app.graph.agent import REFUND_ROUTE
from app.graph.intent import Classifier
from app.graph.resolve import Resolver
from app.graph.state import TurnState, route_by_intent
from app.knowledge.pipeline import RetrievalPipeline
from app.knowledge.query import Expander
from app.memory.budget import Budget
from app.memory.summarizer import Summarizer
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.tools.registry import ToolRegistry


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
    expander: Expander
    registry: ToolRegistry
    session_factory: async_sessionmaker[AsyncSession]
    max_results: int
    # ch07 context layers
    conversations: ConversationRepository
    summarizer: Summarizer
    budget: Budget
    layer2_reply_chars: int
    layer2_tool_inline_tokens: int
    snapshot_top_n: int
    # ch09: pool rows written by log_turn go to the flywheel (None = not scheduled)
    flywheel: Flywheel | None = None


def _by_gate(state: TurnState) -> str:
    return state["gate"] or "weak"


def _after_agent(state: TurnState) -> str:
    return "refund_options" if state["route"] == REFUND_ROUTE else "log_turn"


def build_graph(
    deps: GraphDeps, checkpointer: BaseCheckpointSaver | None, callbacks: list | None = None
) -> CompiledStateGraph:
    """Compile the turn graph; `callbacks` (ch09 tracing) are bound once here and merge with every run config."""
    graph = StateGraph(TurnState)
    graph.add_node(
        "prepare_context",
        make_prepare_context(
            deps.conversations,
            deps.summarizer,
            deps.budget,
            reply_chars=deps.layer2_reply_chars,
            tool_inline_tokens=deps.layer2_tool_inline_tokens,
        ),
    )
    graph.add_node("resolve_reference", nodes.make_resolve_reference(deps.resolver, deps.history_turns))
    graph.add_node("classify_intent", nodes.make_classify_intent(deps.classifier))
    graph.add_node("route", nodes.route)
    graph.add_node("retrieve", nodes.make_retrieve(deps.pipeline, deps.snapshot_top_n))
    graph.add_node("extract_order", refund.extract_order)
    graph.add_node("pick_order", refund.make_pick_order())
    graph.add_node("fetch_order", refund.make_fetch_order(deps.registry, deps.session_factory, deps.max_results))
    graph.add_node("expand_query", refund.make_expand_query(deps.expander))
    graph.add_node("retrieve_multi", refund.make_retrieve_multi(deps.pipeline, deps.snapshot_top_n))
    graph.add_node("refund_options", refund.refund_options)
    graph.add_node("confidence_gate", nodes.make_confidence_gate(deps.pipeline))
    # Shared state schema: the compiled subgraph reads and writes the parent's channels directly.
    graph.add_node("agent", deps.agent)
    graph.add_node("escalate", nodes.escalate)
    graph.add_node("fallback_script", nodes.make_fallback_script(deps.shop_name, deps.agent_name))
    graph.add_node("fallback_reply", nodes.fallback_reply)
    graph.add_node("log_turn", nodes.make_log_turn(deps.messages, deps.flywheel))

    graph.add_edge(START, "prepare_context")
    graph.add_edge("prepare_context", "resolve_reference")
    graph.add_edge("resolve_reference", "classify_intent")
    graph.add_edge("classify_intent", "route")
    graph.add_conditional_edges(
        "route",
        route_by_intent,
        {
            "knowledge": "retrieve",
            "refund_flow": "extract_order",
            "business": "agent",
            "escalate": "escalate",
            "fallback_script": "fallback_script",
        },
    )
    graph.add_edge("retrieve", "confidence_gate")
    graph.add_conditional_edges("extract_order", refund.after_extract, ["fetch_order", "pick_order", "expand_query"])
    graph.add_conditional_edges("pick_order", refund.after_pick, ["fetch_order", "expand_query"])
    graph.add_conditional_edges("fetch_order", refund.after_fetch, ["pick_order", "expand_query"])
    graph.add_edge("expand_query", "retrieve_multi")
    graph.add_edge("retrieve_multi", "confidence_gate")
    # Shared by the knowledge and refund paths: strong evidence -> agent, weak -> scripted fallback.
    graph.add_conditional_edges("confidence_gate", _by_gate, {"strong": "agent", "weak": "fallback_reply"})
    graph.add_conditional_edges("agent", _after_agent, ["refund_options", "log_turn"])
    graph.add_edge("refund_options", "log_turn")
    for node in ("escalate", "fallback_script", "fallback_reply"):
        graph.add_edge(node, "log_turn")
    graph.add_edge("log_turn", END)
    compiled = graph.compile(checkpointer=checkpointer)
    # with_config copies the graph (checkpointer kept); astream / aget_state merge this config with the call's.
    return compiled.with_config(callbacks=callbacks) if callbacks else compiled
