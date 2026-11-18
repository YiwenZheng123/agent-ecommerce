import json

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from sqlalchemy import func, select

from app.core.config import Settings
from app.db.models import Ticket
from app.graph.agent import AGENT_TOOL_NAMES, OfferHumanOptionsArgs, build_agent_graph
from app.graph.state import turn_input
from app.prompts.agent import build_agent_prompt, evidence_message
from app.services.chat_service import EmptyReplyError
from app.tools import build_registry
from tests.fakes import ToolScriptedChatModel, tool_call_chunks
from tests.graph.helpers import collect, deltas, tool_events, wrap_as_node

CITATION = {
    "n": 1,
    "chunk_id": 11,
    "section_path": "Returns",
    "question": "What is the return window?",
    "answer": "30 days from delivery.",
}


def text(*parts: str) -> list[AIMessageChunk]:
    return [AIMessageChunk(content=p) for p in parts]


def make_graph(model, session_factory, **overrides):
    kwargs = dict(
        shop_name="Acme Store",
        agent_name="Ava",
        history_token_budget=2000,
        max_results=5,
        max_steps=5,
        token_budget=100_000,
    )
    kwargs.update(overrides)
    registry = build_registry(Settings(llm_api_key="sk-test", _env_file=None))
    return wrap_as_node(build_agent_graph(model, registry, session_factory, **kwargs))


def make_state(message: str = "Where is my order?", **extra) -> dict:
    return {"messages": [], **turn_input(7, "u1", message, ""), **extra}


async def ticket_count(session_factory) -> int:
    async with session_factory() as session:
        return (await session.execute(select(func.count()).select_from(Ticket))).scalar_one()


async def test_answers_without_tools_in_one_step(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("Hel", "lo!")])
    events, state = await collect(make_graph(model, seeded_session_factory), make_state("hi"))
    assert state["agent_steps"] == 1
    assert state["stop_reason"] == "answered"
    assert deltas(events) == "Hello!"
    assert state["turn_messages"][-1] == AIMessage("Hello!")
    assert state["agent_tokens"] > 0
    assert "agent_llm" in state["trace"]


async def test_one_tool_call_then_answer(seeded_session_factory):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "query_logistics", '{"order_id":"1001"}'),
            text("It is on its way."),
        ]
    )
    events, state = await collect(make_graph(model, seeded_session_factory), make_state())
    kinds = [type(m) for m in state["turn_messages"]]
    assert kinds == [HumanMessage, AIMessage, ToolMessage, AIMessage]
    assert state["turn_messages"][1].tool_calls[0]["args"] == {"order_id": "1001"}
    assert json.loads(state["turn_messages"][2].content)["ok"] is True
    assert [(e["status"], e["ok"]) for e in tool_events(events)] == [("running", None), ("done", True)]
    assert all(e["call_id"] == "c1" and e["name"] == "query_logistics" for e in tool_events(events))
    assert deltas(events) == "It is on its way."
    assert state["agent_steps"] == 2
    assert state["stop_reason"] == "answered"
    assert state["trace"] == ["agent_llm", "agent_tools", "agent_llm"]


async def test_two_step_order_then_logistics(seeded_session_factory):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "query_order", '{"phone":"13800001001"}'),
            tool_call_chunks("c2", "query_logistics", '{"order_id":"1001"}'),
            text("Your order 1001 has shipped."),
        ]
    )
    events, state = await collect(make_graph(model, seeded_session_factory), make_state())
    assert state["agent_steps"] == 3
    done = [e for e in tool_events(events) if e["status"] == "done"]
    assert [(e["name"], e["ok"]) for e in done] == [("query_order", True), ("query_logistics", True)]
    # The second call saw the first tool result.
    assert any(isinstance(m, ToolMessage) for m in model.seen_inputs[1])


async def test_preamble_text_separates_steps_in_stream_only(seeded_session_factory):
    model = ToolScriptedChatModel(
        responses=[
            [AIMessageChunk(content="Let me check."), *tool_call_chunks("c1", "query_logistics", '{"order_id":"1001"}')],
            text("Shipped."),
        ]
    )
    events, state = await collect(make_graph(model, seeded_session_factory), make_state())
    assert deltas(events) == "Let me check.\n\nShipped."
    assert state["turn_messages"][-1].content == "Shipped."


async def test_max_steps_forces_final_answer(seeded_session_factory):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "query_logistics", '{"order_id":"1001"}'),
            [AIMessageChunk(content="Here is what I found."), *tool_call_chunks("c2", "query_logistics", '{"order_id":"1002"}')],
        ]
    )
    events, state = await collect(make_graph(model, seeded_session_factory, max_steps=2), make_state())
    assert model.seen_tool_choice[0] is None
    assert model.seen_tool_choice[1] == "none"
    assert state["stop_reason"] == "max_steps"
    assert state["agent_steps"] == 2
    final = state["turn_messages"][-1]
    assert final.content == "Here is what I found." and not final.tool_calls
    assert len(tool_events(events)) == 2  # only the first step's call ran


async def test_token_budget_forces_final_answer(seeded_session_factory):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "query_logistics", '{"order_id":"1001"}'),
            text("Done."),
        ]
    )
    _, state = await collect(make_graph(model, seeded_session_factory, token_budget=1), make_state())
    assert model.seen_tool_choice[1] == "none"
    assert state["stop_reason"] == "token_budget"


async def test_usage_metadata_preferred_over_estimate(seeded_session_factory):
    usage = {"input_tokens": 40, "output_tokens": 2, "total_tokens": 42}
    model = ToolScriptedChatModel(
        responses=[[AIMessageChunk(content="Hi"), AIMessageChunk(content="!", usage_metadata=usage)]]
    )
    _, state = await collect(make_graph(model, seeded_session_factory), make_state("hi"))
    assert state["agent_tokens"] == 42


async def test_forced_finish_without_text_raises(seeded_session_factory):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "query_logistics", '{"order_id":"1001"}')] * 2
    )
    with pytest.raises(EmptyReplyError):
        await collect(make_graph(model, seeded_session_factory, max_steps=2), make_state())


async def test_offer_human_options_writes_state_not_db(seeded_session_factory):
    args = '{"options":["ticket","human"],"ticket_type":"after_sales","summary":"Broken screen"}'
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "offer_human_options", args), text("You can choose below.")]
    )
    events, state = await collect(make_graph(model, seeded_session_factory), make_state("I want a human"))
    assert state["human_options"] == ["human", "ticket"]
    assert state["ticket_draft"] == {"ticket_type": "after_sales", "description": "Broken screen"}
    assert json.loads(state["turn_messages"][2].content) == {"ok": True}
    assert [(e["status"], e["ok"]) for e in tool_events(events)] == [("running", None), ("done", True)]
    assert await ticket_count(seeded_session_factory) == 0


async def test_offer_human_only_has_no_ticket_draft(seeded_session_factory):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "offer_human_options", '{"options":["human","human"],"summary":"Wants a person"}'),
            text("Choose below."),
        ]
    )
    _, state = await collect(make_graph(model, seeded_session_factory), make_state())
    assert state["human_options"] == ["human"]
    assert state["ticket_draft"] is None


async def test_offer_ticket_without_type_is_invalid(seeded_session_factory):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "offer_human_options", '{"options":["ticket"],"summary":"Broken"}'),
            text("Sorry."),
        ]
    )
    events, state = await collect(make_graph(model, seeded_session_factory), make_state())
    tool_msg = state["turn_messages"][2]
    assert isinstance(tool_msg, ToolMessage)
    assert "Invalid arguments" in tool_msg.content
    assert state["human_options"] == []
    assert state["ticket_draft"] is None
    assert tool_events(events)[-1]["ok"] is False


async def test_invalid_json_args_get_ch02_payload(seeded_session_factory):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "query_logistics", '{"order_id": "10'), text("Sorry.")]
    )
    _, state = await collect(make_graph(model, seeded_session_factory), make_state())
    payload = json.loads(state["turn_messages"][2].content)
    assert payload == {"ok": False, "error": "Invalid tool arguments (not valid JSON)."}


async def test_agent_tools_exclude_create_ticket_and_query_faq(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("Hi")])
    await collect(make_graph(model, seeded_session_factory), make_state("hi"))
    assert set(model.seen_tools[0]) == {"query_order", "query_logistics", "query_product", "offer_human_options"}
    assert set(AGENT_TOOL_NAMES) == {"query_order", "query_logistics", "query_product"}


async def test_disallowed_tool_is_rejected_not_executed(seeded_session_factory):
    args = '{"ticket_type":"complaint","description":"Angry"}'
    model = ToolScriptedChatModel(responses=[tool_call_chunks("c1", "create_ticket", args), text("Sorry.")])
    _, state = await collect(make_graph(model, seeded_session_factory), make_state())
    tool_msg = state["turn_messages"][2]
    assert json.loads(tool_msg.content) == {"ok": False, "error": "Unknown tool"}
    assert await ticket_count(seeded_session_factory) == 0


async def test_evidence_message_included_when_citations_present(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("30 days [1].")])
    state = make_state("What is the return window?", citations=[CITATION], standard_question="Return window")
    await collect(make_graph(model, seeded_session_factory), state)
    systems = [m for m in model.seen_inputs[0] if isinstance(m, SystemMessage)]
    assert any("Knowledge evidence" in m.content and "[1]" in m.content for m in systems)


async def test_no_evidence_message_without_citations(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("Hi")])
    await collect(make_graph(model, seeded_session_factory), make_state("hi"))
    systems = [m for m in model.seen_inputs[0] if isinstance(m, SystemMessage)]
    assert len(systems) == 1


async def test_history_and_turn_messages_reach_model(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("Sure")])
    history = [HumanMessage("earlier"), AIMessage("earlier answer")]
    await collect(make_graph(model, seeded_session_factory), make_state("now", messages=history))
    seen = model.seen_inputs[0]
    assert isinstance(seen[0], SystemMessage)
    assert [m.content for m in seen[1:]] == ["earlier", "earlier answer", "now"]


async def test_tool_markup_raises(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("<DSML tool_call>")])
    with pytest.raises(EmptyReplyError):
        await collect(make_graph(model, seeded_session_factory), make_state())


def test_offer_args_normalize_options():
    args = OfferHumanOptionsArgs(options=["ticket", "human", "ticket"], ticket_type="inquiry", summary="  x  ")
    assert args.options == ["human", "ticket"]
    assert args.summary == "x"


@pytest.mark.parametrize(
    "payload",
    [
        {"options": [], "summary": "x"},
        {"options": ["human"], "summary": ""},
        {"options": ["human"], "summary": "x" * 301},
        {"options": ["ticket"], "summary": "x"},
        {"options": ["robot"], "summary": "x"},
    ],
)
def test_offer_args_reject_bad_input(payload):
    with pytest.raises(ValueError):
        OfferHumanOptionsArgs(**payload)


def test_agent_prompt_rules():
    text_ = build_agent_prompt("Acme Store", "Ava").content
    assert "Acme Store" in text_ and "Ava" in text_
    assert "Knowledge evidence" in text_
    assert "offer_human_options" in text_
    assert "query_faq" not in text_ and "create_ticket" not in text_
    assert "at most one round" not in text_


def test_evidence_message_format_keeps_order():
    second = {**CITATION, "n": 2, "question": "Q2?", "answer": "A2."}
    msg = evidence_message("Return window", [second, CITATION])
    assert isinstance(msg, SystemMessage)
    assert msg.content.startswith("Knowledge evidence")
    assert "Return window" in msg.content
    assert msg.content.index("[2] Q: Q2? A: A2.") < msg.content.index("[1] Q: What is the return window?")
