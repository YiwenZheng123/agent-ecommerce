"""Query-rewrite prompt eval: runs the real model over the rewrite case sets.

Sets: evals/rewrite_cases.jsonl (tuned: the prompt was iterated against it) and
evals/rewrite_cases_holdout.jsonl (written without looking at outputs; never tune on it).
A case passes when the rewrite
- ends with "?" and did not silently fall back to the original (unless the case sets "allow_unchanged");
- contains every `verbatim` entry exactly (case-sensitive: model numbers / specs);
- contains every `must_contain` entry (case-insensitive; "a|b" means either);
- contains none of `must_not_contain` (case-insensitive: emotion, typos, answer markers, invented facts).
Target: pass rate >= 90% on each set.
"""

import asyncio
import json
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.knowledge.query import build_rewriter

HERE = Path(__file__).parent
SETS = (("tuned", HERE / "rewrite_cases.jsonl"), ("held-out", HERE / "rewrite_cases_holdout.jsonl"))


def _has(low: str, needle: str) -> bool:
    return any(alt.strip().lower() in low for alt in needle.split("|"))


def check(case: dict, out: str) -> list[str]:
    low = out.lower()
    problems = []
    if not out.rstrip().endswith("?"):
        problems.append("does not end with '?'")
    if out == case["query"] and not case.get("allow_unchanged"):
        problems.append("fell back to the original sentence (rewrite call failed or was unusable)")
    problems += [f"verbatim {v!r} not kept exactly" for v in case.get("verbatim", []) if v not in out]
    problems += [f"missing {m!r}" for m in case["must_contain"] if not _has(low, m)]
    problems += [f"forbidden {m!r}" for m in case["must_not_contain"] if m.lower() in low]
    return problems


async def main() -> int:
    settings = get_settings()
    print(f"model: {settings.llm_model}  method: {settings.llm_structured_output_method}")
    rewrite = build_rewriter(
        get_chat_model(settings, temperature=0),
        settings.llm_structured_output_method,
        timeout=settings.kb_rewrite_timeout_seconds,
    )

    failed_set = False
    for name, path in SETS:
        cases = [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
        print(f"\n=== {name} set ({path.name}, {len(cases)} cases) ===")
        passed = 0
        for c in cases:
            out = await rewrite(c["query"])
            problems = check(c, out)
            passed += not problems
            print(f"[{'ok' if not problems else 'FAIL'}] {c['query']}\n      -> {out}")
            for p in problems:
                print(f"      {p}")
        rate = passed / len(cases)
        print(f"\n{name}: passed {passed}/{len(cases)} = {rate:.2f}")
        failed_set = failed_set or rate < 0.9
    print("\nRESULT:", "FAIL" if failed_set else "PASS")
    return 1 if failed_set else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
