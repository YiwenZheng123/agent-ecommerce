import pytest

from app.knowledge.confidence import Confidence, ConfidencePolicy, evidence_confidence, is_sufficient

LEGACY = ConfidencePolicy.legacy(0.05)


def test_empty_scores_zero():
    c = evidence_confidence([], False, LEGACY)
    assert c.value == 0.0 and c.top1 == 0.0 and c.n_valid == 0 and c.margin == 0.0 and c.key is False
    assert not is_sufficient(c)


def test_signals():
    p = ConfidencePolicy(0.4, 0.3, 0.2, 0.1, min_item_score=0.1, threshold=0.5)
    c = evidence_confidence([0.9, 0.4, 0.02], True, p)
    assert c.n_valid == 2
    assert c.margin == pytest.approx(0.5)
    assert c.value == pytest.approx(0.4 * 0.9 + 0.3 * 2 / 3 + 0.2 * 0.5 + 0.1)
    assert c.to_dict()["n_valid"] == 2 and c.to_dict()["threshold"] == 0.5


def test_single_item_margin_is_top1():
    c = evidence_confidence([0.7], False, LEGACY)
    assert c.margin == pytest.approx(0.7)


def test_legacy_matches_old_gate():
    assert not is_sufficient(evidence_confidence([0.049], False, LEGACY))
    assert is_sufficient(evidence_confidence([0.05], False, LEGACY))


def test_policy_rejects_bad_weights():
    with pytest.raises(ValueError):
        ConfidencePolicy(0.5, 0.2, 0.1, 0.1, min_item_score=0.0, threshold=0.05)
    with pytest.raises(ValueError):
        ConfidencePolicy(1.2, -0.2, 0.0, 0.0, min_item_score=0.0, threshold=0.05)
