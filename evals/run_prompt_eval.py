"""Prompt eval: runs the real model over evals/prompt_cases.jsonl for manual judging."""

import asyncio
import json
import uuid
from pathlib import Path

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.memory.store import InMemorySessionStore
from app.prompts.customer_service import build_chat_prompt
from app.services.chat_service import ChatService

CASES = Path(__file__).parent / "prompt_cases.jsonl"


async def main() -> None:
    settings = get_settings()
    print(f"model: {settings.llm_model}")
    lines = CASES.read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    for c in cases:
        service = ChatService(
            get_chat_model(settings),
            InMemorySessionStore(),
            build_chat_prompt(settings.shop_name, settings.agent_name),
            settings.history_token_budget,
        )
        session = uuid.uuid4().hex
        print(f"\n=== {c['id']} ===")
        for turn in c["turns"]:
            print(f"[customer] {turn}")
            reply = "".join([t async for t in service.stream_reply(session, turn)])
            print(f"[agent] {reply}")
        print(f"[check] {c['check']}")


if __name__ == "__main__":
    asyncio.run(main())
