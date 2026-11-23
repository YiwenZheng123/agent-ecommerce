from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from app.knowledge.pipeline import Evidence
from evals.run_eval_pipeline import EvalDeps, run_pipeline
from evals.run_rag_eval import JudgeResult


def _item(chunk_id: int, question: str) -> Evidence:
    return Evidence(
        chunk_id=chunk_id,
        section_path=None,
        question=question,
        answer="a",
        category="faq",
        content_type="faq",
        product_category=None,
        retrieval_score=0.5,
        rerank_score=0.5,
        is_key_clause=False,
    )


class FakePipeline:
    def __init__(self, by_query: dict[str, tuple[list[Evidence], str]]) -> None:
        self._by_query = by_query
        self.queries: list[str] = []
        self.kwargs: list[dict] = []

    async def run(self, query, **kwargs):
        self.queries.append(query)
        self.kwargs.append(kwargs)
        items, status = self._by_query[query]
        return SimpleNamespace(
            items=items, status=status, standard_question=query, top_score=0.5, queries=(), confidence=None
        )


class FakeAgent:
    def __init__(self, refused: set[str]) -> None:
        self._refused = refused

    async def ainvoke(self, state):
        refused = {"question": "q", "reason": "r"} if state["resolved_message"] in self._refused else None
        return {"self_check_refused": refused, "turn_messages": [state["turn_messages"][0], AIMessage("answer")]}


class FakeJudge:
    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self, question, citations, answer):
        self.calls += 1
        return JudgeResult(reason="ok", faithful=True, promise_violation=False)


CASES = [
    {"id": "A01", "bucket": "A_policy", "query": "q1", "expect": ["Return policy"]},
    {"id": "A02", "bucket": "A_policy", "query": "q2", "expect": ["Refund time"]},
]


def _deps(pipeline, cases, agent=None, judge=None) -> EvalDeps:
    return EvalDeps(pipeline=pipeline, cases=cases, agent=agent, judge=judge, git_sha="abc1234", kb_chunks=42)


async def test_retrieval_only_pipeline_metrics():
    pipeline = FakePipeline(
        {
            "q1": ([_item(1, "Return policy")], "sufficient"),  # rank 1
            "q2": ([_item(2, "x"), _item(3, "Refund time")], "sufficient"),  # rank 2
        }
    )
    out = await run_pipeline(_deps(pipeline, CASES), retrieval_only=True)
    assert out.dataset_size == 2
    m = out.metrics
    assert m["recall_at_5"] == 1.0 and m["recall_at_10"] == 1.0
    assert m["mrr"] == pytest.approx((1 + 0.5) / 2)
    assert m["faithfulness"] is None and m["refusal_rate"] is None
    assert m["retrieval_only"] is True and m["strategy"] == "hybrid_rerank"
    assert m["git_sha"] == "abc1234" and m["kb_chunks"] == 42
    assert sorted(pipeline.queries) == ["q1", "q2"]  # whole sentence, once per case


async def test_limit_takes_first_cases():
    pipeline = FakePipeline({"q1": ([_item(1, "Return policy")], "sufficient")})
    out = await run_pipeline(_deps(pipeline, CASES), retrieval_only=True, limit=1)
    assert out.dataset_size == 1


async def test_generation_refusal_not_in_faithfulness_denominator():
    cases = [
        *CASES,
        {"id": "D01", "bucket": "D_out_of_kb", "query": "q3", "expect": []},
    ]
    pipeline = FakePipeline(
        {
            "q1": ([_item(1, "Return policy")], "sufficient"),  # answered
            "q2": ([_item(2, "Refund time")], "sufficient"),  # refused by the self-check
            "q3": ([_item(9, "unrelated")], "low_confidence"),  # blocked by the gate
        }
    )
    judge = FakeJudge()
    out = await run_pipeline(
        _deps(pipeline, cases, agent=FakeAgent(refused={"q2"}), judge=judge), retrieval_only=False
    )
    assert judge.calls == 1
    assert out.metrics["faithfulness"] == 1.0
    assert out.metrics["refusal_rate"] == pytest.approx(2 / 3)
    assert out.metrics["recall_at_5"] == 1.0  # D case has no expect and is not scored


@pytest.mark.parametrize("retrieval_only", [True, False])
async def test_retrieval_segment_skips_the_llm_rewriter(retrieval_only):
    """Spec 5: the retrieval segment is local vectors + reranker only (zero API cost), so no query rewrite."""
    pipeline = FakePipeline({"q1": ([_item(1, "Return policy")], "sufficient")})
    deps = _deps(pipeline, CASES[:1], agent=FakeAgent(set()), judge=FakeJudge())
    out = await run_pipeline(deps, retrieval_only=retrieval_only)
    assert pipeline.kwargs == [{"rewrite": False}]
    assert out.metrics["rewrite"] is False
