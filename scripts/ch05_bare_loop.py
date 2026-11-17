"""Chapter 5 warm-up: a bare agent loop (openai SDK only, no framework).

    uv run python scripts/ch05_bare_loop.py ["your question"]
"""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from openai import AsyncOpenAI  # noqa: E402

from app.agent.bare_loop import run_bare_agent  # noqa: E402
from app.core.config import get_settings  # noqa: E402

DEFAULT_QUESTION = "My order 1001 — has it shipped and where is it now?"
SYSTEM = "You are a customer service agent. Use tools to look up orders and shipping."


async def main() -> None:
    s = get_settings()
    client = AsyncOpenAI(
        base_url=s.llm_base_url,
        api_key=s.llm_api_key.get_secret_value(),
    )
    question = " ".join(sys.argv[1:]) or DEFAULT_QUESTION
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    result = await run_bare_agent(client, s.llm_model, messages, extra_body=s.llm_extra_body)
    print(f"\nstopped={result.stopped} steps={result.steps}")
    print(f"answer: {result.answer}")


if __name__ == "__main__":
    asyncio.run(main())
