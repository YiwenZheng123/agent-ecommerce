"""Tool-selection eval: first model call only, compares the first tool call with expectations.

Exit code 1 when accuracy (excluding `repeat` cases) is below 0.9.
"""

import asyncio
import json
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.prompts.customer_service import build_chat_prompt
from app.tools import build_registry

CASES = Path(__file__).parent / "tool_cases.jsonl"
THRESHOLD = 0.9


def _matches(expect_tool: str | None, expect_args: dict, call: dict | None) -> bool:
    if expect_tool is None:
        return call is None
    if expect_tool.startswith("not:"):
        return call is None or call["name"] != expect_tool.removeprefix("not:")
    if call is None or call["name"] != expect_tool:
        return False
    args = call["args"]
    return all(
        str(args.get(key, "")).strip().lower() == str(value).strip().lower()
        for key, value in expect_args.items()
    )


async def main() -> int:
    settings = get_settings()
    print(f"model: {settings.llm_model}")
    model = get_chat_model(settings).bind_tools(build_registry(settings).bind_schemas())
    prompt = build_chat_prompt(settings.shop_name, settings.agent_name)
    lines = CASES.read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]

    scored = passed = 0
    for c in cases:
        runs = int(c.get("repeat", 1))
        hits = 0
        got_desc = []
        for _ in range(runs):
            reply = await model.ainvoke(prompt.format_messages(history=[], input=c["input"]))
            call = reply.tool_calls[0] if reply.tool_calls else None
            hits += _matches(c["expect_tool"], c.get("expect_args", {}), call)
            got_desc.append(f"{call['name']}{json.dumps(call['args'])}" if call else "no tool")
        expected = f"{c['expect_tool']} {json.dumps(c.get('expect_args', {}))}"
        if runs > 1:
            print(f"[rate ] {c['id']:<28}{hits}/{runs} hit  expected {expected}")
            for g in got_desc:
                print(f"        got {g}")
            continue
        ok = hits == 1
        scored += 1
        passed += ok
        print(f"[{'ok' if ok else 'FAIL'}] {c['id']:<28}expected {expected}  got {got_desc[0]}")

    if scored == 0:
        print("no scored cases")
        return 1
    accuracy = passed / scored
    print(f"\ntool accuracy: {passed}/{scored} = {accuracy:.2f} (threshold {THRESHOLD})")
    ok = accuracy >= THRESHOLD
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
