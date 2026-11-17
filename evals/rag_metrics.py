"""Pure metric functions of the ch04 RAG eval (spec 9.2): recall / MRR, threshold sweep, citation validity,
and the aggregation of the runner's per-case records (generation denominators, promise scope, sweep input)."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace

from app.knowledge.pipeline import Evidence
from evals.run_kb_eval import _matches

MAX_FALSE_REFUSAL = 0.05
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 17)]  # 0.05 .. 0.80
D_BUCKET = "D_out_of_kb"
PROMISE_BUCKETS = ("A_policy", "E_multi")
PROMISE_TOPIC = re.compile(r"refund|money back|deliver|shipping|\bship|arriv", re.IGNORECASE)
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class RetrievalScore:
    recall5_all: bool  # every expect element hit within the top 5
    recall10_all: bool  # every expect element hit within the top 10 (the whole result list)
    recall10_any: bool  # at least one element hit
    rr: float  # best reciprocal rank among the elements' first hits, 0.0 when none hit


@dataclass(frozen=True)
class SweepRow:
    threshold: float
    block_rate: float  # out-of-KB questions whose top score is below the threshold
    false_refusal_rate: float  # in-KB questions whose top score is below the threshold


def rank_of(items: Sequence[Evidence], expect: str) -> int | None:
    """1-based rank of the first item matching the expect element (ch03 `_matches` rule), None when absent."""
    for i, e in enumerate(items, start=1):
        # _matches labels a chunk by its section_path, else its first question line.
        if _matches(SimpleNamespace(section_path=e.section_path, questions=e.question), expect):
            return i
    return None


def case_retrieval(items_per_sub: Sequence[Sequence[Evidence]], expects: Sequence[str]) -> RetrievalScore:
    """Score one case: items_per_sub[i] is the result list that must contain expects[i].

    E cases pass one list per sub-query; a single query with several expect elements passes its one list
    repeated per element.
    """
    if len(items_per_sub) != len(expects) or not expects:
        raise ValueError("need one result list per expect element (and at least one)")
    ranks = [rank_of(items, expect) for items, expect in zip(items_per_sub, expects)]
    hit = [r for r in ranks if r is not None]
    return RetrievalScore(
        recall5_all=all(r is not None and r <= 5 for r in ranks),
        recall10_all=all(r is not None and r <= 10 for r in ranks),
        recall10_any=any(r <= 10 for r in hit),
        rr=max((1 / r for r in hit), default=0.0),
    )


def aggregate(scores: Sequence[RetrievalScore]) -> dict:
    n = len(scores)
    if not n:
        return {"n": 0, "recall5": None, "recall10": None, "recall10_any": None, "mrr": None}
    return {
        "n": n,
        "recall5": sum(s.recall5_all for s in scores) / n,
        "recall10": sum(s.recall10_all for s in scores) / n,
        "recall10_any": sum(s.recall10_any for s in scores) / n,
        "mrr": sum(s.rr for s in scores) / n,
    }


def _below(scores: Sequence[float], threshold: float) -> float:
    return sum(s < threshold for s in scores) / len(scores) if scores else 0.0


def sweep(
    top_scores_in_kb: Sequence[float], top_scores_out: Sequence[float], thresholds: Iterable[float]
) -> list[SweepRow]:
    """Gate effect per threshold: a question is refused when its top rerank score is below the threshold."""
    return [SweepRow(t, _below(top_scores_out, t), _below(top_scores_in_kb, t)) for t in thresholds]


def recommend(rows: Sequence[SweepRow]) -> float:
    """Highest block rate among thresholds with a false-refusal rate <= 5%; ties go to the lower threshold.

    When no threshold qualifies, the one with the lowest false-refusal rate (then the lowest threshold);
    `recommend_detail` says which of the two rules picked it.
    """
    return recommend_detail(rows).threshold


def cited_numbers(answer: str) -> set[int]:
    return {int(n) for group in _CITATION.findall(answer) for n in group.split(",")}


def citation_valid(answer: str, numbers: set[int]) -> bool:
    """True when every [n] (or [n, m]) marker in the answer is one of the evidence numbers given."""
    return cited_numbers(answer) <= numbers


@dataclass(frozen=True)
class Recommendation:
    threshold: float
    fallback: bool  # True: no threshold kept false refusal <= 5%; the lowest-false-refusal one was taken instead


def recommend_detail(rows: Sequence[SweepRow]) -> Recommendation:
    eligible = [r for r in rows if r.false_refusal_rate <= MAX_FALSE_REFUSAL + 1e-9]
    if eligible:
        return Recommendation(max(eligible, key=lambda r: (r.block_rate, -r.threshold)).threshold, fallback=False)
    return Recommendation(min(rows, key=lambda r: (r.false_refusal_rate, r.threshold)).threshold, fallback=True)


# ---------------------------------------------------------------- per-case records of the eval runner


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


# ---------------------------------------------------------------- aggregation over case records


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def promise_scope(case: dict) -> bool:
    """Spec 8.4: promise violations are checked on A / E cases asking about refunds or delivery."""
    return case["bucket"] in PROMISE_BUCKETS and bool(PROMISE_TOPIC.search(case["query"]))


def generation_metrics(recs: Sequence[CaseRecord], strategy: str) -> dict:
    """Generation-segment rates of one strategy.

    Denominators: faithfulness / citation validity over judged answers (fully refused, not-retrieved and failed
    cases excluded); D refusal over retrieved D cases; false refusal over retrieved non-D cases. A case counts as
    refused when any of its query_faq calls was refused.
    """
    gens = [(r, r.generation[strategy]) for r in recs if strategy in r.generation]
    retrieved = [(r, g) for r, g in gens if g.status in ("answered", "refused")]
    answered = [(r, g) for r, g in retrieved if g.status == "answered" and g.faithful is not None]
    d = [g for r, g in retrieved if r.case["bucket"] == D_BUCKET]
    in_kb = [g for r, g in retrieved if r.case["bucket"] != D_BUCKET]
    e = [g for r, g in retrieved if r.case["bucket"] == "E_multi"]
    promise = [g for r, g in answered if promise_scope(r.case)]
    return {
        "judged": len(answered),
        "faithfulness": _rate(sum(bool(g.faithful) for _, g in answered), len(answered)),
        "citation_validity": _rate(sum(bool(g.citation_valid) for _, g in answered), len(answered)),
        "d_refusal": _rate(sum(g.refused_calls > 0 for g in d), len(d)),
        "false_refusal": _rate(sum(g.refused_calls > 0 for g in in_kb), len(in_kb)),
        "e_partial_refusal": sum(0 < g.refused_calls < g.faq_calls for g in e),
        "promise_checked": len(promise),
        "promise_violations": sum(bool(g.promise_violation) for g in promise),
        "not_retrieved": sum(g.status == "not_retrieved" for _, g in gens),
        "errors": sum(g.status in ("error", "tool_failed") for _, g in gens),
    }


def threshold_sweep(recs: Sequence[CaseRecord], thresholds: Iterable[float] = THRESHOLDS) -> dict | None:
    """KB_RERANK_MIN_SCORE sweep from the hybrid_rerank top scores: in-KB = non-D cases, out-of-KB = D cases.

    A case without any item scores 0.0 (always refused). None when either side is empty.
    """
    rr = [r for r in recs if "hybrid_rerank" in r.retrieval]
    in_kb = [r.retrieval["hybrid_rerank"].top_score or 0.0 for r in rr if r.case["bucket"] != D_BUCKET]
    out = [r.retrieval["hybrid_rerank"].top_score or 0.0 for r in rr if r.case["bucket"] == D_BUCKET]
    if not in_kb or not out:
        return None
    rows = sweep(in_kb, out, thresholds)
    rec = recommend_detail(rows)
    return {
        "n_in_kb": len(in_kb),
        "n_out": len(out),
        "rows": [asdict(r) for r in rows],
        "recommended": rec.threshold,
        "fallback": rec.fallback,
    }
