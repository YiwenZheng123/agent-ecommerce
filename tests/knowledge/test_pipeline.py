import pytest

from app.knowledge.confidence import ConfidencePolicy
from app.knowledge.ingest import ingest_drafts
from app.knowledge.pipeline import STRATEGIES, Evidence, PipelineResult
from app.knowledge.query import Synonyms
from app.knowledge.reranker import RerankerUnavailableError
from app.knowledge.types import ChunkDraft
from app.knowledge.vector_store import KnowledgeEmptyError, KnowledgeUnavailableError
from tests.knowledge.fakes import (
    POSTAGE_ALIASES,
    FakeEmbedder,
    FakeReranker,
    FakeVectorStore,
    kb_drafts_with_products,
    make_fake_pipeline,
    seed_kb,
)


class SpyStore(FakeVectorStore):
    def __init__(self):
        super().__init__()
        self.calls: list[tuple[str, str | None]] = []

    def search_dense(self, vector, limit, expr=None):
        self.calls.append(("dense", expr))
        return super().search_dense(vector, limit, expr)

    def search_bm25(self, text, limit, expr=None):
        self.calls.append(("bm25", expr))
        return super().search_bm25(text, limit, expr)

    def hybrid_search(self, vector, text, **kw):
        # Record only the top-level call: the fake's hybrid calls the two single-route searches itself.
        n = len(self.calls)
        out = super().hybrid_search(vector, text, **kw)
        del self.calls[n:]
        self.calls.append(("hybrid", kw.get("expr")))
        return out


async def build(session_factory, **kw):
    emb = FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES)
    store = kw.pop("store", None) or FakeVectorStore()
    reranker = kw.pop("reranker", None) or FakeReranker()
    await seed_kb(session_factory, emb, store, kb_drafts_with_products())
    pipeline = make_fake_pipeline(session_factory, embedder=emb, store=store, reranker=reranker, **kw)
    return pipeline, emb, store, reranker


async def test_hybrid_rerank_orders_by_rerank_score(session_factory):
    pipeline, *_ = await build(session_factory)
    result = await pipeline.run("laptop battery warranty")
    assert isinstance(result, PipelineResult) and result.strategy == "hybrid_rerank"
    assert result.items and all(isinstance(e, Evidence) for e in result.items)
    assert result.items[0].category == "warranty"
    assert result.items[0].question == "How long is the warranty on laptops?"
    scores = [e.rerank_score for e in result.items]
    assert None not in scores and scores == sorted(scores, reverse=True)
    assert result.top_score == scores[0]
    assert result.items[0].retrieval_score > 0 and result.items[0].product_category == "electronics"
    assert result.status == "sufficient"


async def test_low_confidence_when_top_below_threshold(session_factory):
    pipeline, *_ = await build(session_factory, min_rerank_score=0.99)
    assert pipeline.min_rerank_score == 0.99
    result = await pipeline.run("laptop battery warranty zebra")  # fake reranker: 3 of 4 words match -> 0.75
    assert result.status == "low_confidence" and result.items and result.top_score < 0.99


async def test_pipeline_attaches_confidence(session_factory):
    pipeline, *_ = await build(session_factory)
    result = await pipeline.run("laptop battery warranty")
    assert result.confidence is not None and result.confidence.top1 == result.top_score
    assert (await pipeline.run("laptop battery warranty", strategy="hybrid")).confidence is None


async def test_pipeline_policy_decides_status(session_factory):
    policy = ConfidencePolicy.legacy(0.99)
    pipeline, *_ = await build(session_factory, policy=policy)
    assert pipeline.policy is policy
    result = await pipeline.run("laptop battery warranty zebra")  # top1 0.75 < 0.99
    assert result.status == "low_confidence" and result.confidence.value < result.confidence.threshold


async def test_gate_off_returns_sufficient(session_factory):
    pipeline, *_ = await build(session_factory, min_rerank_score=0.99)
    query = "laptop battery warranty zebra"  # fake reranker: 0.75, below the 0.99 threshold
    assert (await pipeline.run(query)).status == "low_confidence"
    result = await pipeline.run(query, gate=False)
    assert result.status == "sufficient" and result.items and result.top_score < 0.99


async def test_empty_result_is_low_confidence(session_factory):
    pipeline, *_ = await build(session_factory)
    result = await pipeline.run("zzzqqq", strategy="bm25")
    assert result.items == [] and result.status == "low_confidence" and result.top_score is None


async def test_strategies_differ_only_in_retrieval(session_factory):
    async def rewriter(question: str) -> str:
        return "laptop battery warranty"

    store = SpyStore()
    syn = Synonyms([["laptop", "notebook"]])
    pipeline, emb, store, reranker = await build(session_factory, store=store, rewriter=rewriter, synonyms=syn)
    emb.calls.clear()
    store.calls.clear()
    results = {}
    for strategy in STRATEGIES:
        results[strategy] = await pipeline.run("my notebook battery?", strategy=strategy)
    assert {r.standard_question for r in results.values()} == {"laptop battery warranty"}
    assert len({r.bm25_query for r in results.values()}) == 1
    assert [name for name, _ in store.calls] == ["dense", "bm25", "hybrid", "hybrid"]
    assert emb.calls == [["laptop battery warranty"]] * 3  # dense, hybrid, hybrid_rerank embed q, never bm25_query
    assert len(reranker.calls) == 1  # only hybrid_rerank
    assert all(r.status == "sufficient" for r in results.values())
    assert results["dense"].items[0].rerank_score is None
    assert results["hybrid"].items[0].rerank_score is None
    assert results["bm25"].items[0].retrieval_score >= 1.0  # BM25 score, not cosine


async def test_rewrite_false_skips_rewriter(session_factory):
    async def boom(question: str) -> str:
        raise AssertionError("rewriter must not run")

    pipeline, *_ = await build(session_factory, rewriter=boom)
    result = await pipeline.run("laptop battery warranty", rewrite=False)
    assert result.standard_question == "laptop battery warranty"


async def test_category_filter_passed_to_store(session_factory):
    store = SpyStore()
    pipeline, *_ = await build(session_factory, store=store)
    expr = 'product_category in ["apparel", "general"]'
    for strategy in STRATEGIES:
        store.calls.clear()
        result = await pipeline.run("how do I exchange size", product_category="apparel", strategy=strategy)
        assert store.calls and all(e == expr for _, e in store.calls), strategy
        assert all(e.product_category != "electronics" for e in result.items)
    store.calls.clear()
    await pipeline.run("how do I exchange size")
    assert store.calls == [("hybrid", None)]
    with pytest.raises(ValueError):
        await pipeline.run("x", product_category="toys")


async def test_synonyms_only_on_bm25_query(session_factory):
    syn = Synonyms([["postage", "shipping fee"]])
    pipeline, emb, *_ = await build(session_factory, synonyms=syn)
    emb.calls.clear()
    result = await pipeline.run("postage")
    assert result.standard_question == "postage"
    assert "shipping fee" in result.bm25_query
    assert emb.calls == [["postage"]]


async def test_pending_rows_dropped(session_factory):
    pipeline, emb, store, _ = await build(session_factory)
    pending = await ingest_drafts(
        session_factory,
        [ChunkDraft("delivery", "postage postage", "pending answer", None, "text", False, "x#0:P")],
    )
    pending_id = pending.chunk_ids[0]
    vec = emb.encode(["postage"])[0]
    store.vectors[pending_id] = list(vec)
    store.vectors[999_999] = list(vec)
    for strategy in STRATEGIES:
        result = await pipeline.run("postage", strategy=strategy)
        ids = [e.chunk_id for e in result.items]
        assert pending_id not in ids and 999_999 not in ids


async def test_reranker_error_propagates(session_factory):
    pipeline, *_ = await build(session_factory, reranker=FakeReranker(fail=True))
    with pytest.raises(RerankerUnavailableError):
        await pipeline.run("postage")
    assert (await pipeline.run("postage", strategy="hybrid")).items  # other strategies never touch it


async def test_store_error_propagates(session_factory):
    pipeline, _, store, _ = await build(session_factory)
    store.fail = True
    with pytest.raises(KnowledgeUnavailableError):
        await pipeline.run("postage")


async def test_route_scores(session_factory):
    pipeline, *_ = await build(session_factory)
    scores = await pipeline.route_scores("laptop battery warranty")
    assert scores
    top = max(scores.values(), key=lambda s: s["rerank"] or 0)
    assert top["rrf"] is not None and top["bm25"] is not None and top["dense"] is not None
    assert all(set(s) == {"dense", "bm25", "rrf", "rerank"} for s in scores.values())


async def test_route_scores_without_rewrite_skips_the_rewriter(session_factory):
    calls: list[str] = []

    async def rewriter(question: str) -> str:
        calls.append(question)
        return question

    pipeline, *_ = await build(session_factory, rewriter=rewriter)
    assert await pipeline.route_scores("laptop battery warranty", rewrite=False)
    assert calls == []
    await pipeline.route_scores("laptop battery warranty")
    assert calls == ["laptop battery warranty"]


async def test_hybrid_fills_rerank_top_k_despite_non_done_ids(session_factory):
    pipeline, emb, store, _ = await build(session_factory, rerank_top_k=3)
    pending = await ingest_drafts(
        session_factory,
        [ChunkDraft("delivery", f"postage {n}", "pending answer", None, "text", False, f"x#{n}:P") for n in range(2)],
    )
    vec = emb.encode(["postage"])[0]
    for chunk_id in pending.chunk_ids:
        store.vectors[chunk_id] = list(vec)  # best dense match, but not `done` in MySQL
    result = await pipeline.run("postage", strategy="hybrid")
    assert not set(pending.chunk_ids) & {e.chunk_id for e in result.items}
    assert len(result.items) == 3


async def test_empty_collection_raises_instead_of_low_confidence(session_factory):
    pipeline = make_fake_pipeline(session_factory, embedder=FakeEmbedder(dim=1024), store=FakeVectorStore())
    with pytest.raises(KnowledgeEmptyError):
        await pipeline.run("How much is postage?")
