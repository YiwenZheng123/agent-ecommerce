from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.prompts.customer_service import SYSTEM_PROMPT, build_chat_prompt


def test_system_prompt_variables():
    assert set(SYSTEM_PROMPT.input_variables) == {"shop_name", "agent_name"}


def test_chat_prompt_layout():
    prompt = build_chat_prompt("Acme Store", "Ava")
    messages = prompt.format_messages(
        history=[HumanMessage("hi"), AIMessage("hello")],
        input="where is my order?",
    )
    assert len(messages) == 4
    assert isinstance(messages[0], SystemMessage)
    assert "Acme Store" in messages[0].content
    assert "Ava" in messages[0].content
    assert "English" in messages[0].content
    assert isinstance(messages[1], HumanMessage)
    assert isinstance(messages[2], AIMessage)
    assert isinstance(messages[3], HumanMessage)
    assert messages[3].content == "where is my order?"


def test_input_with_braces_is_literal():
    prompt = build_chat_prompt("Acme Store", "Ava")
    messages = prompt.format_messages(history=[], input="{not_a_var}")
    assert messages[-1].content == "{not_a_var}"


def _system_text() -> str:
    prompt = build_chat_prompt("Acme Store", "Ava")
    return prompt.format_messages(history=[], input="hi")[0].content


def test_system_prompt_is_tool_aware():
    text = _system_text().lower()
    assert "no tools" not in text
    assert "truncated" in text
    assert "order id or phone" in text
    assert "explicitly asks" in text
    assert "create_ticket" in text


def test_system_prompt_checks_faq_before_clarifying():
    text = _system_text()
    assert "call query_faq first" in text
    assert "after the FAQ has been checked" in text
