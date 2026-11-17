"""Pure metric functions of the ch04 RAG eval (spec 9.2): recall / MRR, threshold sweep, citation validity."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace

from app.knowledge.pipeline import Evidence
from evals.run_kb_eval import _matches

MAX_FALSE_REFUSAL = 0.05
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

    When no threshold qualifies, the one with the lowest false-refusal rate (then the lowest threshold).
    """
    eligible = [r for r in rows if r.false_refusal_rate <= MAX_FALSE_REFUSAL + 1e-9]
    if eligible:
        return max(eligible, key=lambda r: (r.block_rate, -r.threshold)).threshold
    return min(rows, key=lambda r: (r.false_refusal_rate, r.threshold)).threshold


def cited_numbers(answer: str) -> set[int]:
    return {int(n) for group in _CITATION.findall(answer) for n in group.split(",")}


def citation_valid(answer: str, numbers: set[int]) -> bool:
    """True when every [n] (or [n, m]) marker in the answer is one of the evidence numbers given."""
    return cited_numbers(answer) <= numbers
