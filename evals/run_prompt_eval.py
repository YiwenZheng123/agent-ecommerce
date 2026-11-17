"""Prompt eval: runs the real model (full stream_turn, with tools) over evals/prompt_cases.jsonl
for manual judging. Chat data lives in a fresh in-memory SQLite per case; `query_faq` uses the real
retrieval pipeline (Docker MySQL + Milvus + GPU) and the production self-check, so a built and
vectorized KB is required."""

import asyncio
import json
import sys
from pathlib import Path

from app.core.config import get_settings
from app.knowledge.mining import EVAL_USER_ID  # never mined: see pending_transcripts
from app.services.chat_service import TextDelta
from evals.harness import build_eval_service, build_real_pipeline, build_real_self_checker

CASES = Path(__file__).parent / "prompt_cases.jsonl"


async def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # cases include non-ASCII input; Windows consoles default to cp1252
    settings = get_settings()
    print(f"model: {settings.llm_model}")
    lines = CASES.read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    knowledge, engine = build_real_pipeline(settings)
    self_checker = build_real_self_checker(settings)
    try:
        await _run(settings, cases, knowledge, self_checker)
    finally:
        await engine.dispose()


async def _run(settings, cases: list[dict], knowledge, self_checker) -> None:
    for c in cases:
        service, conversations = await build_eval_service(settings, knowledge, self_checker)  # fresh DB per case
        conversation_id = await conversations.create(EVAL_USER_ID)
        print(f"\n=== {c['id']} ===")
        for turn in c["turns"]:
            print(f"[customer] {turn}")
            reply = "".join(
                [e.text async for e in service.stream_turn(conversation_id, turn, user_id=EVAL_USER_ID) if isinstance(e, TextDelta)]
            )
            print(f"[agent] {reply}")
        print(f"[check] {c['check']}")


if __name__ == "__main__":
    asyncio.run(main())
