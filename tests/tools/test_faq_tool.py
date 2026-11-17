import json

import pytest
from pydantic import ValidationError

from app.knowledge.pipeline import Evidence, PipelineResult
from app.tools.definitions.faq import query_faq
from app.tools.registry import ToolContext, ToolRegistry
from tests.knowledge.fakes import (
    POSTAGE_ALIASES,
    FakeEmbedder,
    FakeVectorStore,
    kb_drafts_with_products,
    make_fake_pipeline,
    seed_kb,
)

LOW = {
    "ok": True,
    "evidence": "low_confidence",
    "standard_question": "q",
    "top_score": 0.1,
    "threshold": 0.3,
    "items": [],
    "message": "No reliable FAQ evidence.",
}
UNAVAILABLE = {"ok": False, "error": "The lookup service is temporarily unavailable."}


def ev(i: int) -> Evidence:
    return Evidence(i, f"S > {i}", f"Q{i}?", f"A{i}", "faq", "text", "general", 1.0 / i, 1.0 / i)


class StubPipeline:
    min_rerank_score = 0.3

    def __init__(self, result: PipelineResult):
        self.result = result
        self.calls: list[tuple[str, str | None]] = []

    async def run(self, question, *, product_category=None, **kw):
        self.calls.append((question, product_category))
        return self.result


def sufficient(n: int) -> PipelineResult:
    items = [ev(i) for i in range(1, n + 1)]
    return PipelineResult("raw", "standard", "bm25", "hybrid_rerank", "sufficient", items, 1.0)


def make_ctx(knowledge) -> ToolContext:
    return ToolContext(
        conversation_id=1,
        session_factory=None,  # type: ignore[arg-type]
        max_results=10,
        user_id="u1",
        knowledge=knowledge,
    )


def faq_call(**args) -> dict:
    return {"name": "query_faq", "args": args, "id": "c1", "type": "tool_call"}


def registry() -> ToolRegistry:
    reg = ToolRegistry(timeout_seconds=2, max_retries=1, backoff_seconds=0)
    reg.register(query_faq)
    return reg


async def test_query_faq_returns_numbered_items():
    pipeline = StubPipeline(sufficient(5))
    res = await query_faq.ainvoke({"question": "  How do returns work?  ", "context": make_ctx(pipeline)})
    assert res["ok"] is True
    assert res["evidence"] == "sufficient"
    assert res["standard_question"] == "standard"
    assert [i["n"] for i in res["items"]] == [1, 2, 3, 4, 5]
    assert [i["chunk_id"] for i in res["items"]] == [1, 3, 5, 4, 2]  # edge ordered
    assert set(res["items"][0]) == {"n", "chunk_id", "section_path", "question", "answer"}
    assert pipeline.calls == [("How do returns work?", None)]
    json.dumps(res)


async def test_query_faq_passes_product_category():
    pipeline = StubPipeline(sufficient(1))
    await query_faq.ainvoke(
        {"question": "Is it durable?", "product_category": "apparel", "context": make_ctx(pipeline)}
    )
    assert pipeline.calls == [("Is it durable?", "apparel")]


async def test_query_faq_low_confidence_payload():
    result = PipelineResult("raw", "q", "bm25", "hybrid_rerank", "low_confidence", [ev(1)], 0.1)
    res = await query_faq.ainvoke({"question": "weather?", "context": make_ctx(StubPipeline(result))})
    assert res == LOW


async def test_query_faq_low_confidence_without_items_has_null_top_score():
    result = PipelineResult("raw", "q", "bm25", "hybrid_rerank", "low_confidence", [], None)
    res = await query_faq.ainvoke({"question": "weather?", "context": make_ctx(StubPipeline(result))})
    assert res["top_score"] is None
    assert res["items"] == []
    assert res["threshold"] == 0.3


async def test_query_faq_accepts_model_numbers():
    pipeline = StubPipeline(sufficient(1))
    res = await query_faq.ainvoke({"question": "Is the K8 compatible with Mac?", "context": make_ctx(pipeline)})
    assert res["ok"] is True


@pytest.mark.parametrize("question", ["", "   ", "x" * 301])
async def test_query_faq_rejects_bad_length(question):
    with pytest.raises(ValidationError):
        await query_faq.ainvoke({"question": question, "context": make_ctx(StubPipeline(sufficient(1)))})


@pytest.mark.parametrize("category", ["toys", "general"])
async def test_query_faq_rejects_unknown_category(category):
    pipeline = StubPipeline(sufficient(1))
    result = await registry().execute(
        faq_call(question="Is it safe?", product_category=category), make_ctx(pipeline)
    )
    assert result.ok is False
    assert json.loads(result.content)["error"].startswith("Invalid arguments")
    assert pipeline.calls == []


async def test_query_faq_no_pipeline_is_unavailable():
    result = await registry().execute(faq_call(question="Returns?"), make_ctx(None))
    assert json.loads(result.content) == UNAVAILABLE


async def test_query_faq_with_real_pipeline(session_factory):
    emb, store = FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES), FakeVectorStore()
    await seed_kb(session_factory, emb, store, kb_drafts_with_products())
    pipeline = make_fake_pipeline(session_factory, embedder=emb, store=store)
    res = await query_faq.ainvoke({"question": "How much does shipping cost?", "context": make_ctx(pipeline)})
    assert res["evidence"] == "sufficient"
    assert res["items"][0]["question"] == "How much does shipping cost?"
    assert [i["n"] for i in res["items"]] == list(range(1, len(res["items"]) + 1))


async def test_faq_store_down_returns_unavailable(session_factory):
    store = FakeVectorStore()
    store.fail = True
    pipeline = make_fake_pipeline(session_factory, embedder=FakeEmbedder(dim=1024), store=store)
    result = await registry().execute(faq_call(question="postage"), make_ctx(pipeline))
    assert result.ok is False
    assert json.loads(result.content) == UNAVAILABLE


class CountingStore(FakeVectorStore):
    def __init__(self) -> None:
        super().__init__()
        self.count_calls = 0

    def count(self) -> int:
        self.count_calls += 1
        return super().count()


async def test_faq_empty_collection_is_unavailable_not_low_confidence(session_factory):
    store = CountingStore()  # nothing vectorized: the collection is empty (or missing)
    pipeline = make_fake_pipeline(session_factory, embedder=FakeEmbedder(dim=1024), store=store)
    result = await registry().execute(faq_call(question="How much is postage?"), make_ctx(pipeline))
    assert result.ok is False
    assert json.loads(result.content) == UNAVAILABLE
    assert store.count_calls == 1  # checked once, and not retried


async def test_faq_candidates_below_threshold_stay_low_confidence(session_factory):
    emb, store = FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES), CountingStore()
    await seed_kb(session_factory, emb, store, kb_drafts_with_products())
    pipeline = make_fake_pipeline(session_factory, embedder=emb, store=store, min_rerank_score=0.99)
    result = await registry().execute(faq_call(question="laptop battery warranty zebra"), make_ctx(pipeline))
    payload = json.loads(result.content)
    assert result.ok is True and payload["evidence"] == "low_confidence" and payload["top_score"] < 0.99
    assert store.count_calls == 0  # candidates were found: no store-level check needed
