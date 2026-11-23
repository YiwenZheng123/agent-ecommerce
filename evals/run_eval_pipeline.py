"""Automated eval pipeline over the live knowledge segment (ch09 spec 5): one run -> one eval_runs row.

    uv run python -m evals.run_eval_pipeline [--retrieval-only] [--limit N] [--trigger 手动]

Needs the Docker MySQL + Milvus, the built KB and the GPU models. Every case of evals/rag_cases.jsonl goes through the
production retrieval pipeline with its WHOLE question as the query (E-bucket cases are not split into sub-queries, as
online); one `pipeline.run` per case feeds both segments. The run never calls the LLM rewriter (`rewrite=False`, spec
5: the retrieval segment is local vectors + reranker only, zero API cost), so `metrics.rewrite` is false.

Retrieval segment: Recall@5 / Recall@10 / MRR over the cases that have `expect` labels (ch04 matching rule; a case with
several `expect` elements needs all of them in the one result list).

Generation segment (skipped with --retrieval-only): a case the confidence gate blocks counts as refused. Otherwise the
real agent subgraph (self-check -> agent_llm) runs on a minimal TurnState (no checkpointer, no MySQL writes, no pool
rows); a self-check refusal counts as refused, any other answer goes to the faithfulness judge. Faithfulness is judged
answers / answers (refusals are not in the denominator); refusal_rate is refused / evaluated cases.
"""

import argparse
import asyncio
import json
import logging
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from langchain_core.messages import AIMessage

from app.graph.state import turn_input
from app.knowledge.citations import number_evidence
from app.knowledge.snapshot import build_snapshot
from evals.rag_metrics import aggregate, case_retrieval
from evals.run_rag_eval import BUCKETS, REPORTS, Judge, load_cases, with_retry

logger = logging.getLogger(__name__)

STRATEGY = "hybrid_rerank"
SNAPSHOT_TOP_N = 5
CONCURRENCY = 4


@dataclass
class EvalDeps:
    pipeline: Any  # RetrievalPipeline (or a fake): `await run(query)` -> PipelineResult
    cases: list[dict]
    agent: Any = None  # the compiled agent subgraph; generation segment only
    judge: Judge | None = None  # generation segment only
    git_sha: str | None = None
    kb_chunks: int | None = None


@dataclass
class EvalOutcome:
    dataset_size: int
    metrics: dict


@dataclass
class _Generation:
    refused: bool | None = None  # None: the case failed and is left out of both rates
    faithful: bool | None = None  # None: not judged


async def _generate(deps: EvalDeps, case: dict, result) -> _Generation:
    query = case["query"]
    if result.status != "sufficient":
        return _Generation(refused=True)
    citations = number_evidence(result.items)
    state = {
        **turn_input(0, "eval", query),
        "resolved_message": query,
        "route": "knowledge",
        "citations": [c.to_dict() for c in citations],
        "standard_question": result.standard_question,
        "retrieval_snapshot": build_snapshot(result, SNAPSHOT_TOP_N),
    }
    final = await with_retry(lambda: deps.agent.ainvoke(state))
    if final.get("self_check_refused"):
        return _Generation(refused=True)
    last = final["turn_messages"][-1]
    if not isinstance(last, AIMessage) or not last.text.strip():
        raise RuntimeError("agent returned no answer")
    verdict = await with_retry(lambda: deps.judge(query, citations, last.text))
    return _Generation(refused=False, faithful=verdict.faithful)


async def run_pipeline(deps: EvalDeps, *, retrieval_only: bool, limit: int | None = None) -> EvalOutcome:
    cases = deps.cases[:limit] if limit else list(deps.cases)
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def one(case: dict):
        async with semaphore:
            # rewrite=False: no LLM call in the retrieval segment. A backend outage fails the whole run: no row.
            result = await deps.pipeline.run(case["query"], rewrite=False)
            score = case_retrieval([result.items] * len(case["expect"]), case["expect"]) if case["expect"] else None
            if retrieval_only:
                return score, None
            try:
                return score, await _generate(deps, case, result)
            except Exception as exc:  # one failed case must not sink the run; log the type only (no user text)
                logger.warning("eval case %s generation failed (%s)", case.get("id"), type(exc).__name__)
                return score, _Generation()

    done = await asyncio.gather(*(one(c) for c in cases))
    agg = aggregate([s for s, _ in done if s is not None])
    metrics: dict[str, Any] = {
        "recall_at_5": agg["recall5"],
        "recall_at_10": agg["recall10"],
        "mrr": agg["mrr"],
        "faithfulness": None,
        "refusal_rate": None,
        "strategy": STRATEGY,
        "retrieval_only": retrieval_only,
        "rewrite": False,  # earlier rows (no key) ran the LLM rewriter: not directly comparable
        "git_sha": deps.git_sha,
        "kb_chunks": deps.kb_chunks,
    }
    if not retrieval_only:
        gens = [g for _, g in done if g is not None and g.refused is not None]
        judged = [g for g in gens if g.faithful is not None]
        metrics["faithfulness"] = sum(g.faithful for g in judged) / len(judged) if judged else None
        metrics["refusal_rate"] = sum(g.refused for g in gens) / len(gens) if gens else None
        metrics["generation_errors"] = len(done) - len(gens)
    return EvalOutcome(len(cases), metrics)


# ---------------------------------------------------------------- real wiring


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
        return out.stdout.strip() or None
    except Exception:
        return None


async def build_retrieval_deps(limit: int | None = None) -> EvalDeps:
    """Retrieval-only deps from the API's own singletons (what the scheduler uses inside the server)."""
    from sqlalchemy import func, select

    from app.api.deps import get_pipeline, get_session_factory
    from app.db.models import KnowledgeChunk

    async with get_session_factory()() as session:
        kb_chunks = await session.scalar(
            select(func.count()).select_from(KnowledgeChunk).where(KnowledgeChunk.vectorize_status == "done")
        )
    sha = await asyncio.to_thread(_git_sha)
    return EvalDeps(get_pipeline(), load_cases(BUCKETS, limit), git_sha=sha, kb_chunks=kb_chunks)


async def build_full_deps(limit: int | None = None) -> EvalDeps:
    from app.api.deps import build_knowledge_agent
    from app.core.config import get_settings
    from app.memory import tokens
    from evals.run_rag_eval import build_real_judge

    settings = get_settings()
    tokens.configure(settings.token_chars_per_token)
    deps = await build_retrieval_deps(limit)
    deps.agent = build_knowledge_agent()
    deps.judge = build_real_judge(settings)
    return deps


def build_report(outcome: EvalOutcome, stamp: str) -> str:
    m = outcome.metrics

    def fmt(v: float | None) -> str:
        return "-" if v is None else f"{v:.3f}"

    lines = [
        f"# Eval run {stamp}",
        "",
        f"- cases: {outcome.dataset_size}, strategy: {m['strategy']}, retrieval only: {m['retrieval_only']}, "
        f"rewrite: {m['rewrite']}",
        f"- git: {m['git_sha']}, KB chunks (done): {m['kb_chunks']}",
        "",
        "| metric | value |",
        "| --- | --- |",
        *(f"| {k} | {fmt(m[k])} |" for k in ("recall_at_5", "recall_at_10", "mrr", "faithfulness", "refusal_rate")),
    ]
    if "generation_errors" in m:
        lines.append(f"| generation_errors | {m['generation_errors']} |")
    lines += [
        "",
        "Queries are whole sentences (E-bucket cases are not split into sub-queries) and the confidence gate is the "
        "production one, so Recall can sit below the ch04 sub-query numbers.",
    ]
    return "\n".join(lines) + "\n"


async def main(argv: Sequence[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--retrieval-only", action="store_true", help="skip the generation segment (no LLM calls at all)")
    parser.add_argument("--limit", type=int, help="first N cases")
    parser.add_argument("--trigger", choices=["手动"], default="手动", help="only 手动 is recorded in ch09")
    args = parser.parse_args(argv)

    from app.api.deps import get_engine, get_session_factory
    from app.repositories.review import ReviewRepository

    try:
        deps = await (build_retrieval_deps if args.retrieval_only else build_full_deps)(args.limit)
        outcome = await run_pipeline(deps, retrieval_only=args.retrieval_only, limit=args.limit)
        run_id = await ReviewRepository(get_session_factory()).add_eval_run(outcome.dataset_size, outcome.metrics)
    finally:
        await get_engine().dispose()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"eval-run-{stamp}.md"
    path.write_text(build_report(outcome, stamp), encoding="utf-8")
    print(json.dumps(outcome.metrics, ensure_ascii=False, indent=2))
    print(f"eval_runs id={run_id}\nreport: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
