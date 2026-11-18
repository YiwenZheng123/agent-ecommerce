import json
from pathlib import Path
from types import SimpleNamespace

from app.agent.bare_loop import run_bare_agent


def _resp(content=None, tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _call(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id, type="function", function=SimpleNamespace(name=name, arguments=arguments)
    )


class FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kw):
        self.calls.append(json.loads(json.dumps(kw, default=str)))
        if len(self._responses) > 1:
            return self._responses.pop(0)
        return self._responses[0]


async def test_no_tool_call_answers_in_one_step():
    client = FakeClient([_resp(content="Hi")])
    result = await run_bare_agent(client, "m", [{"role": "user", "content": "yo"}], log=lambda s: None)
    assert result.steps == 1
    assert result.stopped == "answered"
    assert result.answer == "Hi"


async def test_tool_result_is_fed_back_then_answers():
    client = FakeClient(
        [
            _resp(tool_calls=[_call("c1", "query_logistics", '{"order_id": "1001"}')]),
            _resp(content="Shipped"),
        ]
    )
    result = await run_bare_agent(client, "m", [{"role": "user", "content": "q"}], log=lambda s: None)
    assert result.steps == 2
    assert result.answer == "Shipped"
    msgs = client.calls[1]["messages"]
    assistant = [m for m in msgs if m["role"] == "assistant"][0]
    assert assistant["tool_calls"][0]["id"] == "c1"
    tool = [m for m in msgs if m["role"] == "tool"][0]
    assert tool["tool_call_id"] == "c1"
    assert "1001" in tool["content"]
    json.loads(tool["content"])


async def test_stops_at_max_steps():
    client = FakeClient([_resp(tool_calls=[_call("c", "query_order", '{"order_id": "1001"}')])])
    result = await run_bare_agent(
        client, "m", [{"role": "user", "content": "q"}], max_steps=3, log=lambda s: None
    )
    assert result.steps == 3
    assert result.stopped == "max_steps"
    assert result.answer is None


async def test_invalid_json_args_return_error_to_model():
    client = FakeClient(
        [_resp(tool_calls=[_call("c1", "query_order", "{bad")]), _resp(content="Sorry")]
    )
    result = await run_bare_agent(client, "m", [{"role": "user", "content": "q"}], log=lambda s: None)
    tool = [m for m in client.calls[1]["messages"] if m["role"] == "tool"][0]
    assert "Invalid arguments" in tool["content"]
    assert result.answer == "Sorry"


def test_bare_loop_has_no_framework_imports():
    src = (Path(__file__).parents[2] / "app" / "agent" / "bare_loop.py").read_text(encoding="utf-8")
    assert "langchain" not in src
    assert "langgraph" not in src
