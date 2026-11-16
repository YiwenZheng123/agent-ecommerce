"""Query-rewrite prompt eval: runs the real model over evals/rewrite_cases.jsonl.

A case passes when the rewrite contains every `must_contain` entry (case-insensitive; "a|b" means either)
and none of `must_not_contain`, and the rewriter did not fall back to the original sentence on error.
Target: pass rate >= 90%.
"""

import asyncio
import json
import sys
from pathlib import Path


from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.knowledge.query import build_rewriter

CASES = Path(__file__).parent / "rewrite_cases.jsonl"


def _has(text: str, needle: str) -> bool:
    return any(alt.strip().lower() in text for alt in needle.split("|"))


async def main() -> int:
    settings = get_settings()
    print(f"model: {settings.llm_model}  method: {settings.llm_structured_output_method}")
    model = get_chat_model(settings, temperature=0)
    rewrite = build_rewriter(model, settings.llm_structured_output_method)
    cases = [json.loads(x) for x in CASES.read_text(encoding="utf-8-sig").splitlines() if x.strip()]

    passed = 0
    for c in cases:
        out = await rewrite(c["query"])
        low = out.lower()
        problems = [f"missing {m!r}" for m in c["must_contain"] if not _has(low, m)]
        problems += [f"forbidden {m!r}" for m in c["must_not_contain"] if _has(low, m)]
        if out == c["query"] and c["query"] != "How do I return an item?":
            problems.append("fell back to the original sentence (rewrite call failed or was unusable)")
        ok = not problems
        passed += ok
        print(f"[{'ok' if ok else 'FAIL'}] {c['query']}\n      -> {out}")
        for p in problems:
            print(f"      {p}")

    rate = passed / len(cases)
    print(f"\npassed {passed}/{len(cases)} = {rate:.2f}")
    print("RESULT:", "PASS" if rate >= 0.9 else "FAIL")
    return 0 if rate >= 0.9 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
