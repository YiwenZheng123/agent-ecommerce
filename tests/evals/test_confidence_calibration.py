from app.knowledge.confidence import ConfidencePolicy
from evals.rag_metrics import D_BUCKET, MAX_FALSE_REFUSAL
from evals.run_confidence_calibration import CaseScores, grid_search


def _cases(in_kb: list[list[float]], d: list[list[float]]) -> list[CaseScores]:
    out = [CaseScores(f"A{i}", "A_policy", s, False) for i, s in enumerate(in_kb)]
    return out + [CaseScores(f"D{i}", D_BUCKET, s, False) for i, s in enumerate(d)]


def test_grid_prefers_simpler_on_tie():
    # top-1 alone separates the buckets perfectly; count / margin / key alone cannot, so mixtures only tie at best.
    cases = _cases([[0.9, 0.9]] * 3, [[0.3, 0.1]] * 1)
    res = grid_search(cases)
    p = res.best
    assert (p.w_top1, p.w_count, p.w_margin, p.w_key) == (1.0, 0.0, 0.0, 0.0)
    assert res.block_rate == 1.0 and res.false_refusal_rate == 0.0 and not res.fallback
    assert p.threshold == 0.35  # lowest grid threshold above the D score
    assert res.legacy_row.threshold == 0.05


def test_grid_respects_false_refusal_cap():
    # two of twenty in-KB cases (10%) score below the D case: blocking D would need > 5% false refusal.
    cases = _cases([[0.9]] * 18 + [[0.1]] * 2, [[0.3]])
    res = grid_search(cases)
    assert not res.fallback
    assert res.false_refusal_rate <= MAX_FALSE_REFUSAL
    assert res.block_rate == 0.0


def test_grid_fallback_when_nothing_eligible():
    # every in-KB case scores 0.0 (no evidence): any threshold > 0 refuses them all; threshold floor 0.05 > 0.
    cases = _cases([[]] * 4, [[0.5]])
    res = grid_search(cases)
    assert res.fallback
    assert res.false_refusal_rate == 1.0
    assert isinstance(res.best, ConfidencePolicy)
