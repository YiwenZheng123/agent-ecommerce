"""Conversation-mining prompt eval: runs the real model over evals/kb_mining_cases.jsonl.

All cases go to the extractor as ONE batch (like a production batch), conversation ids 1..N.
Per case: expected points hit / missed, and wrong extractions (a forbidden string in a pair, any pair
from a case that expects nothing, or a number in the answer that the agent never said).
Target: points hit >= 90%, wrong extractions 0.
"""

import asyncio
import json
import re
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.knowledge.mining import Transcript, build_llm_extractor

CASES = Path(__file__).parent / "kb_mining_cases.jsonl"
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _hit(point: dict, texts: list[str]) -> bool:
    return any(all(k.lower() in t for k in point["keywords"]) for t in texts)


async def main() -> int:
    settings = get_settings()
    print(f"model: {settings.llm_model}  method: {settings.llm_structured_output_method}")
    extractor = build_llm_extractor(get_chat_model(settings, temperature=0), settings.llm_structured_output_method)
    lines = CASES.read_text(encoding="utf-8-sig").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    transcripts = [Transcript(i, [tuple(x) for x in c["lines"]]) for i, c in enumerate(cases, start=1)]

    try:
        pairs = await extractor(transcripts)
    except Exception as exc:
        print(f"ERROR {type(exc).__name__}: {exc}")
        print("RESULT: FAIL")
        return 1

    points = hits = wrong = 0
    for i, c in enumerate(cases, start=1):
        mine = [p for p in pairs if p.source_conversation_id == i]
        texts = [f"{p.question}\n{p.answer}".lower() for p in mine]
        agent_numbers = set(NUMBER.findall(" ".join(t for r, t in c["lines"] if r == "assistant")))
        missed = [pt["point"] for pt in c["expect"] if not _hit(pt, texts)]
        points += len(c["expect"])
        hits += len(c["expect"]) - len(missed)
        bad: list[str] = []
        for p, t in zip(mine, texts):
            if not c["expect"]:
                bad.append(f"nothing expected: {p.question!r}")
            for f in c["forbid"]:
                if f.lower() in t:
                    bad.append(f"forbidden {f!r} in {p.question!r} / {p.answer!r}")
            invented = set(NUMBER.findall(p.answer)) - agent_numbers
            if invented:
                bad.append(f"ungrounded numbers {sorted(invented)} in {p.answer!r}")
        wrong += len(bad)
        flag = "ok" if not missed and not bad else "DIFF"
        print(f"\n[{flag}] {c['id']}: hit {len(c['expect']) - len(missed)}/{len(c['expect'])}, pairs {len(mine)}")
        for p in mine:
            print(f"    - ({p.category}) Q: {p.question}\n      A: {p.answer}")
        for m in missed:
            print(f"    MISSED: {m}")
        for b in bad:
            print(f"    WRONG: {b}")

    rate = hits / points if points else 1.0
    print(f"\nexpected points hit: {hits}/{points} = {rate:.2f}")
    print(f"wrong extractions: {wrong}")
    print(f"total pairs: {len(pairs)}")
    fail = rate < 0.9 or wrong > 0
    print("RESULT:", "FAIL" if fail else "PASS")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
