import json
import logging

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from sqlalchemy import func, select

from app.core.config import Settings
from app.db.models import Ticket
from app.graph.agent import (
    AGENT_TOOL_NAMES,
    OfferHumanOptionsArgs,
    RefundVerdictArgs,
    build_agent_graph,
    offer_human_options,
    output_cap_kwargs,
)
from app.graph.orders import order_summary
from app.graph.state import turn_input
from app.knowledge.self_check import FaqCheck, build_self_checker
from app.prompts.agent import MATERIALS_HEADER, MATERIALS_SECTIONS, build_agent_prompt
from app.services.chat_service import EmptyReplyError
from app.tools import build_registry
from app.tools.mock_data import get_order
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
        max_results=5,
        max_steps=5,
        token_budget=100_000,
        max_output_tokens=2000,
        tool_result_max_tokens=1200,
        layer1_budget=100_000,
    )
    kwargs.update(overrides)
    registry = build_registry(Settings(llm_api_key="sk-test", _env_file=None))
    return wrap_as_node(build_agent_graph(model, registry, session_factory, **kwargs))


def make_state(message: str = "Where is my order?", **extra) -> dict:
    return {"messages": [], **turn_input(7, "u1", message), **extra}


def make_context(summary: str | None = None, layer2: list | None = None, layer1: list | None = None) -> dict:
    """The shape prepare_context writes (Task 7)."""
    return {
        "summary": summary,
        "layer2": layer2 or [],
        "layer1": layer1 or [],
        "layer2_tokens": 0,
        "layer1_tokens": 0,
        "summary_upto": 0,
        "layer1_from": 0,
    }


def materials(model, call: int = 0) -> str | None:
    """The materials message of one model call (the HumanMessage starting with the materials header), or None."""
    found = [
        m.content
        for m in model.seen_inputs[call]
        if isinstance(m, HumanMessage) and m.content.startswith(MATERIALS_HEADER)
    ]
    assert len(found) <= 1
    return found[0] if found else None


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


async def test_evidence_in_materials_message_when_citations_present(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("30 days [1].")])
    state = make_state("What is the return window?", citations=[CITATION], standard_question="Return window")
    await collect(make_graph(model, seeded_session_factory), state)
    content = materials(model)
    assert "Knowledge evidence" in content and "[1] Q: What is the return window?" in content
    systems = [m for m in model.seen_inputs[0] if isinstance(m, SystemMessage)]
    assert len(systems) == 1 and "30 days from delivery." not in systems[0].content


async def test_no_evidence_message_without_citations(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("Hi")])
    await collect(make_graph(model, seeded_session_factory), make_state("hi"))
    systems = [m for m in model.seen_inputs[0] if isinstance(m, SystemMessage)]
    assert len(systems) == 1


async def test_history_and_turn_messages_reach_model(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("Sure")])
    context = make_context(layer2=[HumanMessage("older"), AIMessage("older answer")],
                           layer1=[HumanMessage("earlier"), AIMessage("earlier answer")])
    # `messages` is no longer read by the agent: only the layered context is.
    state = make_state("now", messages=[HumanMessage("ignored")], context=context)
    await collect(make_graph(model, seeded_session_factory), state)
    seen = model.seen_inputs[0]
    assert isinstance(seen[0], SystemMessage)
    assert [m.content for m in seen[1:]] == ["older", "older answer", "earlier", "earlier answer", "now"]


# --- ch07 task 8: layered assembly, materials message, hard limits ---


async def test_exactly_one_system_message_and_order(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("30 days [1].")])
    context = make_context(
        summary="客户报过订单 1003，诉求退货",
        layer2=[HumanMessage("L2 question"), AIMessage("L2 answer…")],
        layer1=[HumanMessage("L1 question"), AIMessage("L1 answer")],
    )
    state = make_state(
        "那个能退吗",
        route="refund_flow",
        order_id="1003",
        order=ORDER_1003,
        resolved_message="Can order 1003 be returned?",
        citations=[CITATION],
        standard_question="Return window",
        context=context,
    )
    await collect(make_graph(model, seeded_session_factory), state)
    seen = model.seen_inputs[0]
    assert [type(m) for m in seen] == [
        SystemMessage, HumanMessage, AIMessage, HumanMessage, AIMessage, HumanMessage, HumanMessage,
    ]
    assert [m.content for m in seen[1:6]] == ["L2 question", "L2 answer…", "L1 question", "L1 answer", "那个能退吗"]
    content = seen[6].content
    assert content == materials(model)
    positions = [content.index(title) for title in MATERIALS_SECTIONS]
    assert positions == sorted(positions)
    assert len(MATERIALS_SECTIONS) == 4
    assert "客户报过订单 1003" in content and "Can order 1003 be returned?" in content
    assert "30 days from delivery." in content
    system = seen[0].content
    assert "客户报过订单" not in system and "30 days from delivery." not in system
    assert "Can order 1003 be returned?" not in system


async def test_refund_decision_in_materials_not_system(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("Hi")])
    await collect(make_graph(model, seeded_session_factory), refund_state(citations=[CITATION]))
    seen = model.seen_inputs[0]
    assert sum(isinstance(m, SystemMessage) for m in seen) == 1
    assert "Refund decision" not in seen[0].content and "Order ID: 1003" not in seen[0].content
    assert "Order ID: 1003" in materials(model)


async def test_prefix_stable_across_two_calls(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("A"), text("B")])
    graph = make_graph(model, seeded_session_factory)
    context = make_context(summary="S", layer2=[HumanMessage("q"), AIMessage("a…")], layer1=[HumanMessage("q1")])
    state = make_state("hi", citations=[CITATION], context=context)
    await collect(graph, state)
    await collect(graph, state)
    first, second = model.seen_inputs
    assert first[:3] == second[:3]
    assert [m.content for m in first[:3]] == [m.content for m in second[:3]]
    assert first == second


async def test_no_materials_message_when_nothing_to_add(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("Hi")])
    state = make_state("hi", resolved_message="hi", context=make_context(layer1=[HumanMessage("x"), AIMessage("y")]))
    await collect(make_graph(model, seeded_session_factory), state)
    seen = model.seen_inputs[0]
    assert materials(model) is None
    assert [m.content for m in seen[1:]] == ["x", "y", "hi"]


async def test_materials_stay_before_this_turns_react_steps(seeded_session_factory):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "query_logistics", '{"order_id":"1001"}'), text("Shipped.")]
    )
    _, state = await collect(make_graph(model, seeded_session_factory), make_state(citations=[CITATION]))
    second = model.seen_inputs[1]
    assert [type(m) for m in second[1:]] == [HumanMessage, HumanMessage, AIMessage, ToolMessage]
    assert second[2].content == materials(model, 1)
    # The materials message never lands in State.
    assert not any(isinstance(m, HumanMessage) and m.content.startswith(MATERIALS_HEADER) for m in state["turn_messages"])


async def test_layer1_tool_items_are_neutralized(seeded_session_factory):
    """Tool steps of earlier turns still reach the model through layer 1 (no longer via MySQL), neutralized."""
    faq_call = AIMessage("", tool_calls=[{"id": "f1", "name": "query_faq", "args": {"question": "q"}, "type": "tool_call"}])
    faq_result = ToolMessage(json.dumps({"ok": True, "items": [{"n": 1, "answer": "30 days."}]}), tool_call_id="f1")
    layer1 = [HumanMessage("return window?"), faq_call, faq_result, AIMessage("It is 30 days [1].")]
    model = ToolScriptedChatModel(responses=[text("Hi")])
    await collect(make_graph(model, seeded_session_factory), make_state("hi", context=make_context(layer1=layer1)))
    seen = model.seen_inputs[0]
    tool_seen = next(m for m in seen if isinstance(m, ToolMessage))
    assert json.loads(tool_seen.content)["items"][0] == {"ref": 1, "answer": "30 days."}
    assert seen[4].content == "It is 30 days."
    assert layer1[3].content == "It is 30 days [1]."  # the context itself is untouched


async def test_layer1_trimmed_to_budget_from_oldest_turn(seeded_session_factory):
    old = [HumanMessage("old " * 200), AIMessage("old answer " * 50)]
    recent = [HumanMessage("recent"), AIMessage("recent answer")]
    model = ToolScriptedChatModel(responses=[text("Hi")])
    graph = make_graph(model, seeded_session_factory, layer1_budget=50)
    await collect(graph, make_state("hi", context=make_context(layer1=[*old, *recent])))
    assert [m.content for m in model.seen_inputs[0][1:]] == ["recent", "recent answer", "hi"]


async def test_output_capped_with_max_tokens(seeded_session_factory):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "query_logistics", '{"order_id":"1001"}'), text("Done.")]
    )
    await collect(make_graph(model, seeded_session_factory, max_output_tokens=321, max_steps=2), make_state())
    assert model.seen_max_tokens == [321, 321]  # normal step and the forced final step
    assert model.seen_extra_body == [{"max_tokens": 321}, {"max_tokens": 321}]
    model = ToolScriptedChatModel(responses=[text("Hi")])
    await collect(make_graph(model, seeded_session_factory, max_output_tokens=123), refund_state())
    assert model.seen_max_tokens == [123]
    assert model.seen_extra_body == [{"max_tokens": 123}]


def test_output_cap_reaches_request_body_for_deepseek():
    """DeepSeek ignores max_completion_tokens (what langchain-openai sends for max_tokens) but honours
    max_tokens in the body; the model's own extra_body (thinking switch) must survive the bound one."""
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(
        model="deepseek-chat",
        api_key="sk-test",
        base_url="http://localhost:1",
        extra_body={"thinking": {"type": "disabled"}},
    )
    cap = output_cap_kwargs(model, 77)
    assert cap == {"max_tokens": 77, "extra_body": {"thinking": {"type": "disabled"}, "max_tokens": 77}}
    for tool_choice in (None, "none"):
        extra = {"tool_choice": tool_choice} if tool_choice else {}
        bound = model.bind_tools([offer_human_options], **extra, **cap)
        payload = model._get_request_payload([HumanMessage("hi")], **bound.kwargs)
        assert payload["extra_body"] == {"thinking": {"type": "disabled"}, "max_tokens": 77}
        assert payload["max_completion_tokens"] == 77
    assert model.extra_body == {"thinking": {"type": "disabled"}}  # not mutated


async def test_tool_result_truncated_to_budget(seeded_session_factory):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "query_product", '{"category":"electronics"}'), text("Here are some.")]
    )
    graph = make_graph(model, seeded_session_factory, tool_result_max_tokens=60)
    _, state = await collect(graph, make_state("show me products"))
    tool_msg = state["turn_messages"][2]
    payload = json.loads(tool_msg.content)
    assert payload["truncated"] is True and payload["ok"] is True
    assert isinstance(payload["partial"], str) and payload["partial"]
    from app.memory.tokens import count_text_tokens

    assert count_text_tokens(tool_msg.content) <= 60


async def test_small_tool_result_not_truncated(seeded_session_factory):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "query_logistics", '{"order_id":"1001"}'), text("Shipped.")]
    )
    _, state = await collect(make_graph(model, seeded_session_factory), make_state())
    assert "partial" not in json.loads(state["turn_messages"][2].content)


async def test_model_ctx_logged_per_step(seeded_session_factory, caplog):
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "query_logistics", '{"order_id":"1001"}'), text("Shipped.")]
    )
    context = make_context(summary="梗概全文", layer2=[HumanMessage("q2"), AIMessage("a2")], layer1=[HumanMessage("q1")])
    state = make_state("我的订单呢", citations=[CITATION], context=context)
    with caplog.at_level(logging.INFO, logger="app.context"):
        await collect(make_graph(model, seeded_session_factory), state)
    records = [r.getMessage() for r in caplog.records if r.name == "app.context"]
    assert len(records) == 2
    for step, record in enumerate(records, start=1):
        header = record.splitlines()[0]
        assert header.startswith("model_ctx conversation=7 ")
        assert f"step={step} " in header
        assert "summary=梗概全文 " in header
        assert "layer2_msgs=2 layer1_msgs=1 window_msgs=3 tokens≈" in header
        assert "[user] 我的订单呢" in record
        assert "30 days from delivery." in record  # materials logged in full
    system_line = next(line for line in records[0].splitlines() if line.startswith("  [system]"))
    assert "tokens" in system_line and len(system_line) < 200  # first 80 chars + token count only
    assert "[tool]" in records[1] and "[tool]" not in records[0]
    # No other logger carries the user's text.
    assert not any("我的订单呢" in r.getMessage() for r in caplog.records if r.name != "app.context")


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


# --- refund mode (ch06 task 5) ---

ORDER_1003 = order_summary(get_order("1003"))


def refund_state(message: str = "Can I return my order?", **extra) -> dict:
    return make_state(message, route="refund_flow", order_id="1003", order=ORDER_1003, **extra)


async def test_refund_mode_binds_verdict_tool(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("Hi")])
    await collect(make_graph(model, seeded_session_factory), refund_state())
    assert set(model.seen_tools[0]) == {
        "query_order", "query_logistics", "query_product", "offer_human_options", "record_refund_verdict",
    }


async def test_business_mode_has_no_verdict_tool(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("Hi")])
    await collect(make_graph(model, seeded_session_factory), make_state("hi", route="business"))
    assert "record_refund_verdict" not in model.seen_tools[0]


async def test_verdict_written_with_state_order_id(seeded_session_factory):
    args = '{"decision":"eligible","reason":"Within 7 days"}'
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "record_refund_verdict", args), text("You can return it [1].")]
    )
    events, state = await collect(make_graph(model, seeded_session_factory), refund_state())
    assert state["refund_verdict"] == {"order_id": "1003", "decision": "eligible", "reason": "Within 7 days"}
    assert json.loads(state["turn_messages"][2].content) == {"ok": True}
    assert tool_events(events)[-1]["ok"] is True
    assert await ticket_count(seeded_session_factory) == 0


async def test_verdict_with_model_order_id_is_rejected(seeded_session_factory):
    args = '{"order_id":"9999","decision":"eligible","reason":"Within 7 days"}'
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "record_refund_verdict", args), text("Sorry.")]
    )
    _, state = await collect(make_graph(model, seeded_session_factory), refund_state())
    assert "Invalid arguments" in state["turn_messages"][2].content
    assert state["refund_verdict"] is None


async def test_verdict_without_order_rejected(seeded_session_factory):
    args = '{"decision":"eligible","reason":"Within 7 days"}'
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "record_refund_verdict", args), text("General policy.")]
    )
    state_in = make_state("Can I return things?", route="refund_flow")
    events, state = await collect(make_graph(model, seeded_session_factory), state_in)
    assert json.loads(state["turn_messages"][2].content) == {"ok": False, "error": "No order is under review."}
    assert state["refund_verdict"] is None
    assert tool_events(events)[-1]["ok"] is False


async def test_verdict_outside_refund_route_rejected(seeded_session_factory):
    args = '{"decision":"eligible","reason":"Within 7 days"}'
    model = ToolScriptedChatModel(
        responses=[tool_call_chunks("c1", "record_refund_verdict", args), text("Sorry.")]
    )
    state_in = make_state("hi", route="business", order_id="1003", order=ORDER_1003)
    _, state = await collect(make_graph(model, seeded_session_factory), state_in)
    assert "No order is under review." in state["turn_messages"][2].content
    assert state["refund_verdict"] is None


async def test_invalid_verdict_args_reported_back(seeded_session_factory):
    model = ToolScriptedChatModel(
        responses=[
            tool_call_chunks("c1", "record_refund_verdict", '{"decision":"maybe","reason":"Unsure"}'),
            tool_call_chunks("c2", "record_refund_verdict", '{"decision":"not_applicable","reason":"Asked about status"}'),
            text("Here is the status."),
        ]
    )
    events, state = await collect(make_graph(model, seeded_session_factory), refund_state())
    first = json.loads(state["turn_messages"][2].content)
    assert first["ok"] is False and first["error"].startswith("Invalid arguments")
    assert any(isinstance(m, ToolMessage) and "Invalid arguments" in m.content for m in model.seen_inputs[1])
    assert state["refund_verdict"] == {
        "order_id": "1003", "decision": "not_applicable", "reason": "Asked about status",
    }


async def test_standardized_question_added_only_when_different(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("A"), text("B"), text("C")])
    graph = make_graph(model, seeded_session_factory)
    await collect(graph, make_state("it is broken", resolved_message="My order 1003 arrived broken"))
    await collect(graph, make_state("same", resolved_message="same"))
    await collect(graph, make_state("no resolve"))
    first, second, third = (materials(model, i) for i in range(3))
    assert "Standardized question\nMy order 1003 arrived broken" in first
    assert second is None and third is None


async def test_refund_decision_precedes_evidence(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("Hi")])
    state_in = refund_state(citations=[CITATION], standard_question="Return window")
    await collect(make_graph(model, seeded_session_factory), state_in)
    content = materials(model)
    assert content.index("Refund decision") < content.index("Knowledge evidence")


@pytest.mark.parametrize(
    "payload",
    [
        {"decision": "maybe", "reason": "x"},
        {"decision": "eligible", "reason": "  "},
        {"decision": "eligible", "reason": "x" * 301},
        {"decision": "eligible", "reason": "x", "order_id": "1003"},
    ],
)
def test_verdict_args_reject_bad_input(payload):
    with pytest.raises(ValueError):
        RefundVerdictArgs(**payload)


async def test_agent_tells_model_when_order_was_picked(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("A"), text("B")])
    graph = make_graph(model, seeded_session_factory)
    await collect(graph, refund_state(trace=["pick_order"]))
    await collect(graph, refund_state())
    picked, typed = materials(model, 0), materials(model, 1)
    assert "selected this order from their order list" in picked
    assert "selected this order" not in typed


SNAPSHOT = {"confidence": {"value": 0.9}, "chunks": [{"chunk_id": 11}]}


class RecordingChecker:
    """A SelfChecker stand-in: records its calls, answers with one fixed verdict for the call it is given."""

    def __init__(self, useful: bool, reason: str = "Evidence does not cover it.") -> None:
        self.useful, self.reason, self.calls = useful, reason, []

    async def __call__(self, raw_question, calls):
        self.calls.append((raw_question, calls))
        return {c.call_id: FaqCheck(c.call_id, self.useful, self.reason) for c in calls}


def has_refusal(model, call: int = 0) -> bool:
    return any(
        isinstance(m, SystemMessage) and "NOT sufficient" in m.content for m in model.seen_inputs[call]
    )


async def test_self_check_skipped_without_evidence(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("Shipped.")])
    checker = RecordingChecker(useful=False)
    graph = make_graph(model, seeded_session_factory, self_checker=checker)
    _, state = await collect(graph, make_state())
    assert checker.calls == []
    assert state["trace"] == ["agent_llm"]
    assert state["low_confidence"] == [] and state["self_check_refused"] is None


async def test_self_check_refusal_pools_and_instructs(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("I cannot confirm that.")])
    checker = RecordingChecker(useful=False, reason="Nothing about Mars.")
    graph = make_graph(model, seeded_session_factory, self_checker=checker)
    state_in = make_state(
        "Do you ship to Mars?", citations=[CITATION], standard_question="Mars shipping", retrieval_snapshot=SNAPSHOT
    )
    events, state = await collect(graph, state_in)
    (raw, calls), = checker.calls
    assert raw == "Do you ship to Mars?"
    assert [(c.call_id, c.question, c.payload) for c in calls] == [
        ("evidence", "Mars shipping", {"items": [CITATION]})
    ]
    assert state["trace"][0] == "self_check" and "agent_llm" in state["trace"]
    assert has_refusal(model)
    assert '"Mars shipping"' in next(
        m.content for m in model.seen_inputs[0] if isinstance(m, SystemMessage) and "NOT sufficient" in m.content
    )
    assert state["self_check_refused"] == {"question": "Mars shipping", "reason": "Nothing about Mars."}
    assert state["low_confidence"] == [
        {
            "raw_question": "Do you ship to Mars?",
            "source": "self_check",
            "reason": "Nothing about Mars.",
            "retrieved_chunks": SNAPSHOT,
        }
    ]
    assert not [e for e in events if e["type"] == "citations"]


async def test_self_check_useful_keeps_evidence_and_adds_no_instruction(seeded_session_factory):
    model = ToolScriptedChatModel(responses=[text("30 days [1].")])
    checker = RecordingChecker(useful=True)
    graph = make_graph(model, seeded_session_factory, self_checker=checker)
    _, state = await collect(graph, make_state(citations=[CITATION], standard_question="Return window"))
    assert len(checker.calls) == 1
    assert not has_refusal(model)
    assert state["self_check_refused"] is None and state["low_confidence"] == []
    assert "Knowledge evidence" in materials(model)


async def test_self_check_failure_fails_open(seeded_session_factory):
    class BrokenStructuredModel:
        def with_structured_output(self, schema, method=None):
            def run(_):
                raise TimeoutError("upstream timed out")

            return RunnableLambda(run)

    checker = build_self_checker(BrokenStructuredModel(), "function_calling", timeout=5)
    model = ToolScriptedChatModel(responses=[text("30 days [1].")])
    graph = make_graph(model, seeded_session_factory, self_checker=checker)
    events, state = await collect(graph, make_state(citations=[CITATION], standard_question="Return window"))
    assert deltas(events) == "30 days [1]."
    assert state["self_check_refused"] is None and state["low_confidence"] == []
    assert not has_refusal(model)
