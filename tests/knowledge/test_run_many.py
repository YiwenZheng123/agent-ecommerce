import pytest

from app.knowledge.vector_store import KnowledgeEmptyError
from tests.knowledge.fakes import (
    POSTAGE_ALIASES,
    FakeEmbedder,
    FakeReranker,
    FakeVectorStore,
    kb_drafts_with_products,
    make_fake_pipeline,
    seed_kb,
)


class ScriptedStore(FakeVectorStore):
    """hybrid_search answers from a script keyed by the bm25 text (the query itself; no synonyms in these tests)."""

    def __init__(self, script=None):
        super().__init__()
        self.script: dict[str, list[tuple[int, float]]] = script or {}
        self.hybrid_calls: list[str] = []

    def hybrid_search(self, vector, text, **kw):
        self.hybrid_calls.append(text)
        return list(self.script[text])


class ScoredReranker(FakeReranker):
    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def score(self, query, passages):
        self.calls.append((query, list(passages)))
        return [self.value] * len(passages)


# Script uses 1-based positions into the seeded chunk ids.
SCRIPT = {
    "std": [(1, 0.9), (2, 0.5)],
    "q1": [(2, 0.8), (3, 0.4)],
    "q2": [(3, 0.7), (4, 0.3)],
}


async def build(session_factory, *, reranker=None, rewriter=None):
    emb = FakeEmbedder(dim=64, aliases=POSTAGE_ALIASES)
    store = ScriptedStore()
    ids = await seed_kb(session_factory, emb, store, kb_drafts_with_products())
    store.script = {q: [(ids[i - 1], s) for i, s in hits] for q, hits in SCRIPT.items()}
    reranker = reranker or FakeReranker()
    pipeline = make_fake_pipeline(
        session_factory, embedder=emb, store=store, reranker=reranker, rewriter=rewriter, min_rerank_score=0.05
    )
    return pipeline, store, reranker, ids


async def test_run_many_dedupes_and_reranks_once(session_factory):
    pipeline, store, reranker, ids = await build(session_factory)
    result = await pipeline.run_many("std", ["q1", "q2"])
    assert sorted(store.hybrid_calls) == ["q1", "q2", "std"]
    assert len(reranker.calls) == 1
    query, passages = reranker.calls[0]
    assert query == "std" and len(passages) == 4
    assert sorted(e.chunk_id for e in result.items) == sorted(ids[:4])
    assert result.queries == ("std", "q1", "q2")
    assert result.standard_question == "std"
    best = {e.chunk_id: e.retrieval_score for e in result.items}
    assert best[ids[1]] == 0.8 and best[ids[2]] == 0.7  # highest score across routes


@pytest.mark.parametrize("value,status", [(0.04, "low_confidence"), (0.06, "sufficient")])
async def test_run_many_gate_matches_run(session_factory, value, status):
    pipeline, *_ = await build(session_factory, reranker=ScoredReranker(value))
    result = await pipeline.run_many("std", ["q1", "q2"])
    assert result.status == status and result.top_score == value


async def test_run_many_empty_collection_raises(session_factory):
    pipeline = make_fake_pipeline(session_factory, store=ScriptedStore({"std": [], "q1": []}))
    with pytest.raises(KnowledgeEmptyError):
        await pipeline.run_many("std", ["q1"])


async def test_run_many_never_rewrites(session_factory):
    calls: list[str] = []

    async def rewriter(question: str) -> str:
        calls.append(question)
        return question

    pipeline, *_ = await build(session_factory, rewriter=rewriter)
    await pipeline.run_many("std", ["q1", "q2"])
    assert calls == []
