"""Multi-signal evidence confidence: a pure function over rerank scores, replacing the single top-1 gate."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ConfidencePolicy:
    w_top1: float
    w_count: float
    w_margin: float
    w_key: float
    min_item_score: float
    threshold: float

    def __post_init__(self) -> None:
        weights = (self.w_top1, self.w_count, self.w_margin, self.w_key)
        if any(w < 0 for w in weights):
            raise ValueError("confidence weights must be non-negative")
        if abs(sum(weights) - 1.0) > 1e-6:
            raise ValueError(f"confidence weights must sum to 1, got {sum(weights)}")

    @classmethod
    def legacy(cls, min_rerank_score: float) -> "ConfidencePolicy":
        """Equivalent to the old gate: top-1 rerank score >= min_rerank_score."""
        return cls(1.0, 0.0, 0.0, 0.0, min_item_score=0.0, threshold=min_rerank_score)


@dataclass(frozen=True)
class Confidence:
    top1: float
    n_valid: int
    margin: float
    key: bool
    value: float
    threshold: float

    def to_dict(self) -> dict:
        return asdict(self)


def evidence_confidence(rerank_scores: Sequence[float], top1_key: bool, policy: ConfidencePolicy) -> Confidence:
    """`rerank_scores` must be sorted descending (pipeline order)."""
    if not rerank_scores:
        return Confidence(0.0, 0, 0.0, False, 0.0, policy.threshold)
    top1 = float(rerank_scores[0])
    n_valid = sum(1 for s in rerank_scores if s >= policy.min_item_score)
    margin = top1 - float(rerank_scores[1]) if len(rerank_scores) > 1 else top1
    value = (
        policy.w_top1 * top1
        + policy.w_count * min(n_valid, 3) / 3
        + policy.w_margin * margin
        + policy.w_key * (1.0 if top1_key else 0.0)
    )
    return Confidence(top1, n_valid, margin, top1_key, value, policy.threshold)


def is_sufficient(c: Confidence) -> bool:
    return c.value >= c.threshold
