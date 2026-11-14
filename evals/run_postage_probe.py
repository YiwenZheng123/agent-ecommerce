"""Postage probe: runs the full stream_turn N times and records the query_faq keyword and hits."""

import asyncio
import json
import sys

from langchain_core.messages import AIMessage

from app.core.config import get_settings
from app.knowledge.mining import EVAL_USER_ID  # never mined: see pending_transcripts
from app.db.engine import create_engine_from_url, make_session_factory
from app.knowledge.embedder import BgeM3Embedder
from app.knowledge.retriever import KnowledgeRetriever
from app.knowledge.vector_store import MilvusVectorStore
from app.services.chat_service import TextDelta
from evals.harness import build_eval_stack, require_knowledge

QUESTION = "How much is postage?"
RUNS = 5


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # replies may contain non-cp1252 characters
    settings = get_settings()
    print(f"model: {settings.llm_model}  question: {QUESTION!r}  runs: {RUNS}")
    # Retrieval needs the `done` knowledge rows, so use the real MySQL instead of the harness SQLite.
    store = MilvusVectorStore(
        settings.milvus_uri,
        settings.milvus_collection,
        BgeM3Embedder.dim,
        timeout=settings.tool_timeout_seconds,
    )
    require_knowledge(store, settings)
    engine = create_engine_from_url(settings.database_url)
    session_factory = make_session_factory(engine)
    embedder = BgeM3Embedder(settings.embedding_model_dir, settings.embedding_device, settings.hf_home)
    knowledge = KnowledgeRetriever(
        session_factory, embedder, store, top_k=settings.kb_top_k, min_score=settings.kb_min_score
    )
    try:
        return await _probe(settings, knowledge, session_factory)
    finally:
        await engine.dispose()


async def _probe(settings, knowledge: KnowledgeRetriever, session_factory) -> int:
    service, conversations, messages = await build_eval_stack(
        settings, knowledge=knowledge, session_factory=session_factory
    )
    hits = calls = 0
    for i in range(1, RUNS + 1):
        conversation_id = await conversations.create(EVAL_USER_ID)
        reply = ""
        async for event in service.stream_turn(conversation_id, QUESTION, user_id=EVAL_USER_ID):
            if isinstance(event, TextDelta):
                reply += event.text
        history = await messages.load_history(conversation_id)
        faq_calls = [
            tc for m in history if isinstance(m, AIMessage) for tc in m.tool_calls if tc["name"] == "query_faq"
        ]
        if not faq_calls:
            print(f"run {i}: no query_faq call; reply: {reply[:200]!r}")
            continue
        calls += 1
        tool_msg = next(m for m in history if m.type == "tool")
        payload = json.loads(tool_msg.content)
        items = payload.get("items") or []
        hit = bool(items)
        hits += hit
        print(
            f"run {i}: keyword={faq_calls[0]['args'].get('keyword')!r} args={faq_calls[0]['args']} "
            f"items={len(items)} hit={hit}"
        )
        print(f"        tool payload: {tool_msg.content[:200]}")
        print(f"        reply: {reply[:200]!r}")
    print(f"\nquery_faq called: {calls}/{RUNS}; hits (non-empty items): {hits}/{RUNS}")
    print(f"miss rate: {(RUNS - hits)}/{RUNS}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
