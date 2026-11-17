"""Chapter 4 RAG eval (spec 9): four retrieval strategies x evals/rag_cases.jsonl, retrieval and generation.

    uv run python -m evals.run_rag_eval [--strategies dense,bm25,hybrid,hybrid_rerank] [--buckets A,D]
                                        [--no-generation] [--limit N] [--concurrency 4]

Needs the Docker MySQL + Milvus, the built KB and the GPU models (loaded in-process).

Retrieval segment (no main model): each case's `query` (E cases: each of its `sub_queries`) goes through
`RetrievalPipeline.run(gate=False)` per strategy. The rewrite is done once per question and shared by the four
strategies. Recall@5 / Recall@10 / MRR use the ch03 matching rule; a case with several `expect` elements counts
as recalled only when every element is hit (E: each sub-query's own list; other buckets: the one query's list).
The `hybrid_rerank` top-1 rerank scores feed the KB_RERANK_MIN_SCORE sweep (a case counts as refused when any of
its sub-queries' top score is below the threshold).

Generation segment (skipped with --no-generation): the main model's tool-call step runs ONCE per case with the
production model, tool schemas and system prompt (no history); its query_faq calls are then executed per strategy
through the production tool registry (so the ToolMessage content is byte-for-byte what query_faq returns online),
with only the retrieval strategy swapped (the confidence gate applies to hybrid_rerank only). Then the shared
ChatService assembly: renumber -> self-check (assess) -> refusal instruction (build_follow_up) -> final answer with
tools bound and tool_choice="none". Calls to other tools (orders, products, tickets) are dropped from the turn and
never executed. The faithfulness judge (JUDGE_MODEL, else LLM_MODEL, temperature 0) judges every case that is not
fully refused. Nothing is written to low_confidence_questions; hybrid_rerank fabrications go to faith_cases.

Writes evals/reports/rag-<YYYYmmdd-HHMMSS>.md and .json.
"""

import argparse
import asyncio
import json
import random
import re
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolCall
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, Field, ValidationError

from app.core.config import Settings, get_settings
from app.core.llm import get_chat_model
from app.knowledge.citations import Citation
from app.knowledge.pipeline import STRATEGIES, PipelineResult, RetrievalPipeline
from app.prompts.judge import JUDGE_PROMPT
from app.services.chat_service import _INVALID_ARGS, _TOO_MANY_CALLS, has_tool_markup
from app.services.faq_turn import FAQ_TOOL, assess, build_follow_up, renumber
from app.tools.registry import ToolContext, ToolResult
from evals.rag_metrics import (
    RetrievalScore,
    aggregate,
    case_retrieval,
    citation_valid,
    rank_of,
    recommend,
    sweep,
)

CASES = Path(__file__).parent / "rag_cases.jsonl"
REPORTS = Path(__file__).parent / "reports"
BUCKETS = ("A_policy", "B_model", "C_colloquial", "D_out_of_kb", "E_multi")
DIFFICULTIES = ("easy", "medium", "hard")
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 17)]  # 0.05 .. 0.80
PROMISE_BUCKETS = ("A_policy", "E_multi")
PROMISE_TOPIC = re.compile(r"refund|money back|deliver|shipping|\bship|arriv", re.IGNORECASE)
RETRY_ATTEMPTS = 4
RETRY_BASE_SECONDS = 2.0
JUDGE_PARSE_ATTEMPTS = 2

KNOWN_LIMITATIONS = [
    "The after-sales manual's \"Regional delivery fees and times\" section is split into 7 chunks that share one "
    "section_path, so for the fee-only cases (A08, A33, C02, C09, C16, E03, E22, E30) any of those 7 chunks counts "
    "as a hit: recall is slightly lenient there.",
    "The item-condition cases (A25, A48, C31, E21) accept FAQ / manual chunks that state only \"unused + original "
    "packaging\" as a hit.",
    "Faithfulness and promise-violation verdicts come from an LLM judge that, unless JUDGE_MODEL is set, is the same "
    "model as the one being judged.",
    "The main model's tool-call step runs once per case and its query_faq calls are shared by the four strategies "
    "(only retrieval differs between strategies); calls to non-FAQ tools (orders, logistics, products, tickets) are "
    "dropped from the turn and never executed, so answers never contain order data.",
    "Cases where the main model called no query_faq are listed as \"not retrieved\" and left out of the "
    "faithfulness, refusal and false-refusal denominators.",
    "Promise violations are counted only for A / E cases whose query is about refunds or delivery (spec 8.4).",
]


# ---------------------------------------------------------------- judge


class JudgeResult(BaseModel):
    # reason first: the upstream sometimes drops it when it comes after the verdict, and explaining first helps.
    reason: str = Field(description="One or two short sentences: the unsupported sentence or promise, or why it is fine.")
    faithful: bool = Field(description="Every store / product claim in the answer is supported by the evidence.")
    promise_violation: bool = Field(description="The answer promises a date or guarantees when money or a parcel arrives.")


Judge = Callable[[str, Sequence[Citation], str], Awaitable[JudgeResult]]


def render_evidence(citations: Sequence[Citation]) -> str:
    if not citations:
        return "(no evidence)"
    return "\n".join(f"[{c.n}] Q: {c.question}\n    A: {c.answer}" for c in citations)


def build_judge(model: BaseChatModel, method: str) -> Judge:
    chain = JUDGE_PROMPT | model.with_structured_output(JudgeResult, method=method)

    async def judge(question: str, citations: Sequence[Citation], answer: str) -> JudgeResult:
        inputs = {"question": question, "evidence": render_evidence(citations), "answer": answer}
        for attempt in range(JUDGE_PARSE_ATTEMPTS):
            try:
                result = await chain.ainvoke(inputs)
                if not isinstance(result, JudgeResult):
                    raise TypeError(f"judge returned {type(result).__name__}, expected JudgeResult")
                return result
            except (ValidationError, OutputParserException, TypeError):
                # The upstream occasionally drops a field of the structured output: ask again once.
                if attempt == JUDGE_PARSE_ATTEMPTS - 1:
                    raise
        raise AssertionError("unreachable")

    return judge


def judge_model_name(settings: Settings) -> str:
    return settings.judge_model or settings.llm_model  # "" counts as unset too


def build_real_judge(settings: Settings) -> Judge:
    judge_settings = settings.model_copy(update={"llm_model": judge_model_name(settings)})
    return build_judge(get_chat_model(judge_settings, temperature=0), settings.llm_structured_output_method)


# ---------------------------------------------------------------- upstream retry


def _transient(exc: BaseException) -> bool:
    if isinstance(exc, (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError)):
        return True
    return isinstance(exc, openai.APIStatusError) and exc.status_code >= 500


async def with_retry(fn: Callable[[], Awaitable[Any]]) -> Any:
    """Retry an upstream call on 429 / 5xx / connection errors with exponential backoff and jitter."""
    for attempt in range(RETRY_ATTEMPTS):
        try:
            return await fn()
        except Exception as exc:
            if attempt == RETRY_ATTEMPTS - 1 or not _transient(exc):
                raise
            await asyncio.sleep(RETRY_BASE_SECONDS * 2**attempt + random.uniform(0, 1))
    raise AssertionError("unreachable")


# ---------------------------------------------------------------- shared rewrite


class RewriteCache:
    """One rewrite per distinct question, shared by every strategy (and by concurrent callers)."""

    def __init__(self, rewriter: Callable[[str], Awaitable[str]]) -> None:
        self._rewriter = rewriter
        self._tasks: dict[str, asyncio.Task] = {}

    async def __call__(self, question: str) -> str:
        task = self._tasks.get(question)
        if task is None:
            task = self._tasks[question] = asyncio.ensure_future(self._rewriter(question))
        return await task


class StrategyKnowledge:
    """What query_faq sees as `context.knowledge`: the real pipeline with the strategy fixed and the rewrite cached."""

    def __init__(self, pipeline: RetrievalPipeline, strategy: str, rewrite: RewriteCache) -> None:
        self._pipeline = pipeline
        self._strategy = strategy
        self._rewrite = rewrite

    @property
    def min_rerank_score(self) -> float:
        return self._pipeline.min_rerank_score

    async def run(self, question: str, *, product_category: str | None = None) -> PipelineResult:
        return await self._pipeline.run(
            await self._rewrite(question),
            product_category=product_category,
            strategy=self._strategy,
            rewrite=False,
            gate=True,  # the pipeline applies the gate to hybrid_rerank only
        )


# ---------------------------------------------------------------- per-case records


@dataclass
class RetrievalRecord:
    score: RetrievalScore | None  # None for D cases
    ranks: list[int | None]
    top_score: float | None  # hybrid_rerank gate input: min over sub-queries of the top-1 score (None = no item)
    top_sections: list[list[str]]  # first 3 labels per sub-query, for the miss list


@dataclass
class GenerationRecord:
    status: str  # "answered" | "refused" | "not_retrieved" | "tool_failed" | "error"
    faq_calls: int = 0
    refused_calls: int = 0
    refusals: list[dict] = field(default_factory=list)
    answer: str = ""
    citations: list[dict] = field(default_factory=list)
    citation_valid: bool | None = None
    faithful: bool | None = None
    promise_violation: bool | None = None
    judge_reason: str = ""
    error: str = ""


@dataclass
class CaseRecord:
    case: dict
    tool_call: dict = field(default_factory=dict)  # the shared main-model step: faq questions / other tools / text
    retrieval: dict[str, RetrievalRecord] = field(default_factory=dict)
    generation: dict[str, GenerationRecord] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _label(e) -> str:
    return e.section_path or e.question


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:300]}"


# ---------------------------------------------------------------- the runner


class RagEval:
    def __init__(
        self,
        settings: Settings,
        pipeline: RetrievalPipeline,
        rewrite: RewriteCache,
        *,
        strategies: Sequence[str],
        generation: bool,
        chat_parts=None,
        self_checker=None,
        judge: Judge | None = None,
        ledger=None,
        session_factory=None,
    ) -> None:
        self._settings = settings
        self._pipeline = pipeline
        self._rewrite = rewrite
        self._strategies = list(strategies)
        self._generation = generation
        if generation:
            model, self._registry, self._prompt = chat_parts
            schemas = self._registry.bind_schemas()
            self._tools_model = model.bind_tools(schemas)
            self._final_model = model.bind_tools(schemas, tool_choice="none")
        self._self_checker = self_checker
        self._judge = judge
        self._ledger = ledger
        self._session_factory = session_factory
        self._judge_model = judge_model_name(settings)

    # ---- retrieval segment

    async def retrieve(self, case: dict, strategy: str) -> RetrievalRecord:
        queries = case.get("sub_queries") or [case["query"]]
        results = []
        for q in queries:
            results.append(
                await self._pipeline.run(
                    await self._rewrite(q),
                    product_category=case.get("product_category"),
                    strategy=strategy,
                    rewrite=False,
                    gate=False,
                )
            )
        expect = case["expect"]
        score, ranks = None, []
        if expect:
            per_sub = [r.items for r in results] if "sub_queries" in case else [results[0].items] * len(expect)
            score = case_retrieval(per_sub, expect)
            ranks = [rank_of(items, e) for items, e in zip(per_sub, expect)]
        tops = [r.top_score if r.top_score is not None else 0.0 for r in results]
        return RetrievalRecord(
            score, ranks, min(tops) if tops else None, [[_label(e) for e in r.items[:3]] for r in results]
        )

    # ---- generation segment

    async def tool_call_step(self, query: str) -> AIMessage:
        base = self._prompt.format_messages(history=[], input=query)
        return await with_retry(lambda: self._tools_model.ainvoke(base))

    async def generate(self, case: dict, first: AIMessage, strategy: str) -> GenerationRecord:
        query = case["query"]
        base = self._prompt.format_messages(history=[], input=query)
        calls = [
            *({"id": c["id"], "name": c["name"], "args": c["args"], "invalid": False} for c in first.tool_calls),
            *({"id": c["id"], "name": c["name"] or "", "args": {}, "invalid": True} for c in first.invalid_tool_calls),
        ]
        for i, call in enumerate(calls):
            call["id"] = call["id"] or f"call_{i}"
        faq = [(i, c) for i, c in enumerate(calls) if c["name"] == FAQ_TOOL]
        if not faq:
            return GenerationRecord("not_retrieved", answer=first.text)

        ai_call_msg = AIMessage(
            content=first.text,
            tool_calls=[ToolCall(id=c["id"], name=c["name"], args=c["args"], type="tool_call") for _, c in faq],
        )
        context = ToolContext(
            0,
            self._session_factory,
            self._settings.tool_max_results,
            "eval",
            StrategyKnowledge(self._pipeline, strategy, self._rewrite),
        )
        results: list[ToolResult] = []
        for i, call in faq:  # same per-call rules as ChatService, the index counts every call of the turn
            if call["invalid"]:
                results.append(ToolResult(call["id"], call["name"], False, _INVALID_ARGS))
            elif i >= self._settings.tool_max_calls_per_turn:
                results.append(ToolResult(call["id"], call["name"], False, _TOO_MANY_CALLS))
            else:
                results.append(
                    await self._registry.execute(
                        {"id": call["id"], "name": call["name"], "args": call["args"], "type": "tool_call"}, context
                    )
                )
        results, faq_calls, citations = renumber(results)
        if not faq_calls:
            failed = "; ".join(r.content for r in results)
            return GenerationRecord("tool_failed", error=f"every query_faq call failed: {failed[:300]}")

        tool_messages = [r.to_message() for r in results]
        outcome = await assess(query, faq_calls, self._self_checker, citations)
        follow_up = build_follow_up(base, ai_call_msg, tool_messages, outcome)
        reply = await with_retry(lambda: self._final_model.ainvoke(follow_up))
        answer = reply.text
        if not answer.strip() or has_tool_markup(answer):
            raise RuntimeError("final answer empty or tool-call markup")

        record = GenerationRecord(
            "refused" if len(outcome.refused) == len(faq_calls) else "answered",
            faq_calls=len(faq_calls),
            refused_calls=len(outcome.refused),
            refusals=[
                {"question": q, "source": source, "reason": reason}
                for (_, source, reason), q in zip(outcome.refused, outcome.refused_questions)
            ],
            answer=answer,
            citations=[c.to_dict() for c in outcome.citations],
        )
        if record.status == "answered":
            numbers = {c.n for c in outcome.citations}
            record.citation_valid = citation_valid(answer, numbers)
            verdict = await with_retry(lambda: self._judge(query, outcome.citations, answer))
            record.faithful = verdict.faithful
            record.promise_violation = verdict.promise_violation
            record.judge_reason = verdict.reason.strip()
            if strategy == "hybrid_rerank" and not verdict.faithful and self._ledger is not None:
                await self._ledger.record_fabrication(
                    eval_id=case["id"],
                    bucket=case["bucket"],
                    query=query,
                    answer=answer,
                    reason=record.judge_reason,
                    citations=record.citations,
                    judge_model=self._judge_model,
                )
        return record

    # ---- one case

    async def run_case(self, case: dict) -> CaseRecord:
        rec = CaseRecord(case)
        for strategy in self._strategies:
            try:
                rec.retrieval[strategy] = await self.retrieve(case, strategy)
            except Exception as exc:
                rec.errors.append(f"retrieval/{strategy}: {_err(exc)}")
        if not self._generation:
            return rec
        try:
            first = await self.tool_call_step(case["query"])
        except Exception as exc:
            rec.errors.append(f"tool-call step: {_err(exc)}")
            for strategy in self._strategies:
                rec.generation[strategy] = GenerationRecord("error", error=f"tool-call step: {_err(exc)}")
            return rec
        rec.tool_call = {
            "faq_questions": [c["args"].get("question") for c in first.tool_calls if c["name"] == FAQ_TOOL],
            "other_tools": [c["name"] for c in first.tool_calls if c["name"] != FAQ_TOOL],
            "invalid_calls": len(first.invalid_tool_calls),
            "text": first.text,
        }
        for strategy in self._strategies:
            try:
                rec.generation[strategy] = await self.generate(case, first, strategy)
            except Exception as exc:
                rec.errors.append(f"generation/{strategy}: {_err(exc)}")
                rec.generation[strategy] = GenerationRecord("error", error=_err(exc))
        return rec

    async def run(self, cases: list[dict], concurrency: int) -> list[CaseRecord]:
        semaphore = asyncio.Semaphore(concurrency)
        done = 0

        async def one(case: dict) -> CaseRecord:
            nonlocal done
            async with semaphore:
                try:
                    rec = await self.run_case(case)
                except Exception as exc:  # never let one case abort the run
                    rec = CaseRecord(case, errors=[f"case: {_err(exc)}"])
            done += 1
            flag = f"  ERRORS: {len(rec.errors)}" if rec.errors else ""
            print(f"[{done}/{len(cases)}] {case['id']}{flag}", flush=True)
            return rec

        return list(await asyncio.gather(*(one(c) for c in cases)))


# ---------------------------------------------------------------- aggregation


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def generation_metrics(recs: list[CaseRecord], strategy: str) -> dict:
    gens = [(r, r.generation[strategy]) for r in recs if strategy in r.generation]
    retrieved = [(r, g) for r, g in gens if g.status in ("answered", "refused")]
    answered = [(r, g) for r, g in retrieved if g.status == "answered" and g.faithful is not None]
    d = [g for r, g in retrieved if r.case["bucket"] == "D_out_of_kb"]
    in_kb = [g for r, g in retrieved if r.case["bucket"] != "D_out_of_kb"]
    e = [g for r, g in retrieved if r.case["bucket"] == "E_multi"]
    promise = [g for r, g in answered if promise_scope(r.case)]
    return {
        "judged": len(answered),
        "faithfulness": _rate(sum(g.faithful for _, g in answered), len(answered)),
        "citation_validity": _rate(sum(bool(g.citation_valid) for _, g in answered), len(answered)),
        "d_refusal": _rate(sum(g.refused_calls > 0 for g in d), len(d)),
        "false_refusal": _rate(sum(g.refused_calls > 0 for g in in_kb), len(in_kb)),
        "e_partial_refusal": sum(0 < g.refused_calls < g.faq_calls for g in e),
        "promise_checked": len(promise),
        "promise_violations": sum(bool(g.promise_violation) for g in promise),
        "not_retrieved": sum(g.status == "not_retrieved" for _, g in gens),
        "errors": sum(g.status in ("error", "tool_failed") for _, g in gens),
    }


def promise_scope(case: dict) -> bool:
    return case["bucket"] in PROMISE_BUCKETS and bool(PROMISE_TOPIC.search(case["query"]))


def metrics(recs: list[CaseRecord], strategy: str, generation: bool) -> dict:
    scores = [r.retrieval[strategy].score for r in recs if strategy in r.retrieval and r.retrieval[strategy].score]
    out = {"retrieval": aggregate(scores)}
    if generation:
        out["generation"] = generation_metrics(recs, strategy)
    return out


def threshold_sweep(recs: list[CaseRecord]) -> dict | None:
    rr = [r for r in recs if "hybrid_rerank" in r.retrieval]
    in_kb = [r.retrieval["hybrid_rerank"].top_score or 0.0 for r in rr if r.case["bucket"] != "D_out_of_kb"]
    out = [r.retrieval["hybrid_rerank"].top_score or 0.0 for r in rr if r.case["bucket"] == "D_out_of_kb"]
    if not in_kb or not out:
        return None
    rows = sweep(in_kb, out, THRESHOLDS)
    return {"n_in_kb": len(in_kb), "n_out": len(out), "rows": [asdict(r) for r in rows], "recommended": recommend(rows)}


# ---------------------------------------------------------------- report


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.1%}"


def _num(x: float | None) -> str:
    return "-" if x is None else f"{x:.3f}"


def _cell(text: str, width: int = 160) -> str:
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= width else text[: width - 3] + "..."


HEAD_RET = "| R@5 | R@10 | R@10 any | MRR |"
HEAD_GEN = " Faithfulness | Citation valid | D refusal | False refusal | E partial refusal | Promise viol. | Not retrieved | Errors |"


def _row(m: dict, generation: bool) -> str:
    r = m["retrieval"]
    cells = f" {r['n']} | {_pct(r['recall5'])} | {_pct(r['recall10'])} | {_pct(r['recall10_any'])} | {_num(r['mrr'])} |"
    if generation:
        g = m["generation"]
        cells += (
            f" {_pct(g['faithfulness'])} ({g['judged']}) | {_pct(g['citation_validity'])} | {_pct(g['d_refusal'])} |"
            f" {_pct(g['false_refusal'])} | {g['e_partial_refusal']} | {g['promise_violations']}/{g['promise_checked']} |"
            f" {g['not_retrieved']} | {g['errors']} |"
        )
    return cells


def _table(first_cols: list[str], rows: list[tuple[list[str], dict]], generation: bool) -> list[str]:
    head = "| " + " | ".join(first_cols) + " | n " + HEAD_RET + (HEAD_GEN if generation else "")
    ncols = head.count("|") - 1
    lines = [head, "|" + "---|" * ncols]
    for keys, m in rows:
        lines.append("| " + " | ".join(keys) + " |" + _row(m, generation))
    return lines


def build_report(recs: list[CaseRecord], meta: dict) -> tuple[str, dict]:
    strategies, generation = meta["strategies"], meta["generation"]
    groups = {
        "overall": {s: metrics(recs, s, generation) for s in strategies},
        "by_bucket": {
            b: {s: metrics([r for r in recs if r.case["bucket"] == b], s, generation) for s in strategies}
            for b in BUCKETS
            # D has no retrieval metrics: its row is only worth showing with the generation columns.
            if any(r.case["bucket"] == b for r in recs) and (generation or b != "D_out_of_kb")
        },
        "by_difficulty": {
            d: {s: metrics([r for r in recs if r.case["difficulty"] == d], s, generation) for s in strategies}
            for d in DIFFICULTIES
            if any(r.case["difficulty"] == d for r in recs)
        },
    }
    sweep_result = threshold_sweep(recs) if "hybrid_rerank" in strategies else None

    md = [f"# RAG eval {meta['timestamp']}", ""]
    md += [
        f"- Judge model: **{meta['judge_model']}** (main model: {meta['main_model']})" if generation
        else f"- Generation segment: off (--no-generation); main model / rewrite: {meta['main_model']}",
        f"- Cases: {len(recs)} (buckets: {', '.join(meta['buckets'])}; limit: {meta['limit'] or 'none'})",
        f"- Strategies: {', '.join(strategies)}; concurrency {meta['concurrency']}; "
        f"current KB_RERANK_MIN_SCORE {meta['min_rerank_score']:.2f}",
        f"- KB: {meta['kb_rows']} done chunks; elapsed {meta['elapsed_seconds']:.0f}s",
        "",
        "Retrieval metrics cover A/B/C/E (n = cases); a case with several expect elements is recalled only when all "
        "are hit (`R@10 any`: at least one; E cases: each sub-query against its own result list)."
        + (
            " Generation: Faithfulness = faithful / judged (count in brackets; fully refused and not-retrieved cases "
            "excluded); D refusal and False refusal count a case as refused when any of its query_faq calls was "
            "refused; E partial refusal = E cases with some but not all calls refused; Promise viol. = violations / "
            "A-E refund-or-delivery cases judged."
            if generation
            else ""
        ),
        "",
        "## Overall",
        "",
        *_table(["Strategy"], [([s], groups["overall"][s]) for s in strategies], generation),
        "",
        "## By bucket",
        "",
        *_table(
            ["Bucket", "Strategy"],
            [([b, s], per[s]) for b, per in groups["by_bucket"].items() for s in strategies],
            generation,
        ),
        "",
        "## By difficulty",
        "",
        *_table(
            ["Difficulty", "Strategy"],
            [([d, s], per[s]) for d, per in groups["by_difficulty"].items() for s in strategies],
            generation,
        ),
        "",
        "## KB_RERANK_MIN_SCORE sweep (hybrid_rerank)",
        "",
    ]
    if sweep_result:
        md += [
            f"In-KB cases: {sweep_result['n_in_kb']} (top score = lowest top-1 rerank score over the case's "
            f"sub-queries); out-of-KB (D) cases: {sweep_result['n_out']}.",
            "",
            "| Threshold | D block rate | False refusal rate |",
            "|---|---|---|",
            *(
                f"| {r['threshold']:.2f} | {_pct(r['block_rate'])} | {_pct(r['false_refusal_rate'])} |"
                for r in sweep_result["rows"]
            ),
            "",
            f"**Recommended KB_RERANK_MIN_SCORE: {sweep_result['recommended']:.2f}** (highest D block rate with "
            "false refusal <= 5%; ties go to the lower threshold).",
        ]
    else:
        md.append("n/a (needs hybrid_rerank and both in-KB and D cases)")

    md += ["", "## Not recalled (Recall@10, all elements)", ""]
    for s in strategies:
        misses = [r for r in recs if s in r.retrieval and r.retrieval[s].score and not r.retrieval[s].score.recall10_all]
        md.append(f"### {s} ({len(misses)})")
        md.append("")
        if misses:
            md += ["| Case | Query | Missed expect | Top 3 retrieved |", "|---|---|---|---|"]
            for r in misses:
                ret = r.retrieval[s]
                for i, (e, rank) in enumerate(zip(r.case["expect"], ret.ranks)):
                    if rank is not None:
                        continue
                    # E: the missed element's own sub-query list; otherwise the one query's list.
                    sub = i if len(ret.top_sections) > 1 else 0
                    query = r.case["sub_queries"][i] if "sub_queries" in r.case else r.case["query"]
                    md.append(
                        f"| {r.case['id']} | {_cell(query, 90)} | {_cell(e, 120)} |"
                        f" {_cell(' ; '.join(ret.top_sections[sub]), 200)} |"
                    )
        md.append("")

    if generation:
        md += ["## Fabrications (judged unfaithful)", ""]
        for s in strategies:
            bad = [r for r in recs if s in r.generation and r.generation[s].faithful is False]
            md += [f"### {s} ({len(bad)})", ""]
            if bad:
                md += ["| Case | Bucket | Query | Judge reason | Answer |", "|---|---|---|---|---|"]
                for r in bad:
                    g = r.generation[s]
                    md.append(
                        f"| {r.case['id']} | {r.case['bucket']} | {_cell(r.case['query'], 90)} |"
                        f" {_cell(g.judge_reason, 220)} | {_cell(g.answer, 220)} |"
                    )
            md.append("")

        md += ["## Main model did not call query_faq (not retrieved)", ""]
        nr = [r for r in recs if any(g.status == "not_retrieved" for g in r.generation.values())]
        if nr:
            md += ["| Case | Bucket | Query | Other tools called | Model reply |", "|---|---|---|---|---|"]
            for r in nr:
                md.append(
                    f"| {r.case['id']} | {r.case['bucket']} | {_cell(r.case['query'], 90)} |"
                    f" {', '.join(r.tool_call.get('other_tools', [])) or '-'} | {_cell(r.tool_call.get('text', ''), 160)} |"
                )
        else:
            md.append("None.")
        md.append("")

        md += ["## Promise violations (A/E refund or delivery cases)", ""]
        pv = [
            (r, s) for r in recs for s in strategies
            if s in r.generation and r.generation[s].promise_violation and promise_scope(r.case)
        ]
        if pv:
            md += ["| Case | Strategy | Query | Judge reason | Answer |", "|---|---|---|---|---|"]
            for r, s in pv:
                g = r.generation[s]
                md.append(
                    f"| {r.case['id']} | {s} | {_cell(r.case['query'], 90)} | {_cell(g.judge_reason, 200)} |"
                    f" {_cell(g.answer, 200)} |"
                )
        else:
            md.append("None.")
        md.append("")

    md += ["## Errors", ""]
    errs = [(r.case["id"], e) for r in recs for e in r.errors] + [
        (r.case["id"], f"{s}: {g.error}") for r in recs for s, g in r.generation.items() if g.status == "tool_failed"
    ]
    md += [f"- {cid}: {_cell(e, 300)}" for cid, e in errs] or ["None."]
    md += ["", "## Known limitations", "", *(f"{i}. {t}" for i, t in enumerate(KNOWN_LIMITATIONS, start=1)), ""]

    data = {
        "meta": meta,
        "metrics": groups,
        "threshold_sweep": sweep_result,
        "known_limitations": KNOWN_LIMITATIONS,
        "cases": [
            {
                "id": r.case["id"],
                "bucket": r.case["bucket"],
                "difficulty": r.case["difficulty"],
                "query": r.case["query"],
                "tool_call": r.tool_call,
                "retrieval": {s: asdict(v) for s, v in r.retrieval.items()},
                "generation": {s: asdict(v) for s, v in r.generation.items()},
                "errors": r.errors,
            }
            for r in recs
        ],
    }
    return "\n".join(md), data


# ---------------------------------------------------------------- CLI


def load_cases(buckets: Sequence[str], limit: int | None) -> list[dict]:
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    cases = [c for c in cases if c["bucket"] in buckets]
    return cases[:limit] if limit else cases


def _parse_buckets(value: str | None) -> list[str]:
    if not value:
        return list(BUCKETS)
    out = []
    for token in (t.strip() for t in value.split(",") if t.strip()):
        match = [b for b in BUCKETS if b == token or b[0] == token.upper()[0]]
        if not match:
            raise SystemExit(f"unknown bucket {token!r}; use A-E or one of {', '.join(BUCKETS)}")
        out += [b for b in match if b not in out]
    return out


def _parse_strategies(value: str | None) -> list[str]:
    if not value:
        return list(STRATEGIES)
    out = [t.strip() for t in value.split(",") if t.strip()]
    unknown = [s for s in out if s not in STRATEGIES]
    if unknown:
        raise SystemExit(f"unknown strategy {unknown}; choose from {', '.join(STRATEGIES)}")
    return out


async def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--strategies", help="comma-separated, default all four")
    parser.add_argument("--buckets", help="comma-separated letters or names, default all five")
    parser.add_argument("--no-generation", action="store_true", help="retrieval segment only")
    parser.add_argument("--limit", type=int, help="first N cases (after the bucket filter)")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args(argv)

    from sqlalchemy import func, select

    from app.db.engine import make_session_factory
    from app.db.models import KnowledgeChunk
    from app.knowledge.query import build_rewriter
    from app.repositories.faith_cases import FaithCaseRepository
    from evals.harness import build_chat_parts, build_real_pipeline, build_real_self_checker

    settings = get_settings()
    strategies = _parse_strategies(args.strategies)
    buckets = _parse_buckets(args.buckets)
    generation = not args.no_generation
    cases = load_cases(buckets, args.limit)
    if not cases:
        raise SystemExit("no cases selected")

    pipeline, engine = build_real_pipeline(settings)  # exits early when Milvus is down or empty
    try:
        session_factory = make_session_factory(engine)
        async with session_factory() as session:
            kb_rows = await session.scalar(
                select(func.count()).select_from(KnowledgeChunk).where(KnowledgeChunk.vectorize_status == "done")
            )
        rewrite = RewriteCache(
            build_rewriter(get_chat_model(settings, temperature=0), settings.llm_structured_output_method)
        )
        runner = RagEval(
            settings,
            pipeline,
            rewrite,
            strategies=strategies,
            generation=generation,
            chat_parts=build_chat_parts(settings) if generation else None,
            self_checker=build_real_self_checker(settings) if generation else None,
            judge=build_real_judge(settings) if generation else None,
            ledger=FaithCaseRepository(session_factory) if generation else None,
            session_factory=session_factory,
        )
        started = time.monotonic()
        print(f"{len(cases)} cases x {len(strategies)} strategies, generation {'on' if generation else 'off'}")
        recs = await runner.run(cases, max(1, args.concurrency))
        elapsed = time.monotonic() - started
    finally:
        await engine.dispose()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    meta = {
        "timestamp": stamp,
        "strategies": strategies,
        "buckets": buckets,
        "limit": args.limit,
        "concurrency": args.concurrency,
        "generation": generation,
        "main_model": settings.llm_model,
        "judge_model": judge_model_name(settings) if generation else None,
        "min_rerank_score": settings.kb_rerank_min_score,
        "kb_rows": kb_rows,
        "elapsed_seconds": elapsed,
    }
    md, data = build_report(recs, meta)
    REPORTS.mkdir(parents=True, exist_ok=True)
    md_path, json_path = REPORTS / f"rag-{stamp}.md", REPORTS / f"rag-{stamp}.json"
    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(md)
    print(f"\nreport: {md_path}\n        {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
