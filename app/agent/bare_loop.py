"""A framework-free agent loop: just the openai SDK, a while loop and two tools."""

import dataclasses
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from openai import AsyncOpenAI

from app.tools.mock_data import get_logistics, get_order

BARE_TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "query_order",
            "description": "Look up an order (status, items, amount) by order id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "The order id, e.g. 1001"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_logistics",
            "description": "Look up shipping / tracking info for an order by order id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "The order id, e.g. 1001"}},
                "required": ["order_id"],
            },
        },
    },
]


@dataclass
class BareResult:
    answer: str | None
    steps: int
    stopped: Literal["answered", "max_steps"]
    messages: list[dict]


def execute_bare_tool(name: str, args: dict) -> dict:
    if name == "query_order":
        fn = get_order
    elif name == "query_logistics":
        fn = get_logistics
    else:
        return {"ok": False, "error": "Unknown tool"}
    data = fn(str(args.get("order_id", "")))
    if data is None:
        return {"ok": False, "error": "Not found"}
    return {"ok": True, "data": dataclasses.asdict(data)}


def _assistant_dict(msg: Any) -> dict:
    d: dict[str, Any] = {"role": "assistant", "content": msg.content}
    if msg.tool_calls:
        d["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]
    return d


async def run_bare_agent(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict],
    *,
    max_steps: int = 5,
    log: Callable[[str], None] = print,
    extra_body: dict | None = None,
) -> BareResult:
    messages = list(messages)
    steps = 0
    while steps < max_steps:
        steps += 1
        kwargs: dict[str, Any] = {"extra_body": extra_body} if extra_body else {}
        resp = await client.chat.completions.create(
            model=model, messages=messages, tools=BARE_TOOLS, **kwargs
        )
        msg = resp.choices[0].message
        messages.append(_assistant_dict(msg))
        if not msg.tool_calls:
            log(f"step {steps}: answer")
            return BareResult(msg.content, steps, "answered", messages)
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments)
                if not isinstance(args, dict):
                    raise ValueError("not an object")
            except ValueError:
                log(f"step {steps}: tool={name} args={tc.function.arguments!r} (invalid)")
                result = {"ok": False, "error": "Invalid arguments: expected a JSON object"}
            else:
                log(f"step {steps}: tool={name} args={args}")
                result = execute_bare_tool(name, args)
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result, default=str)}
            )
    return BareResult(None, steps, "max_steps", messages)
