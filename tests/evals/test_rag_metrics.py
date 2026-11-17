import pytest

from app.knowledge.pipeline import Evidence
from evals.rag_metrics import (
    RetrievalScore,
    SweepRow,
    aggregate,
    case_retrieval,
    citation_valid,
    rank_of,
    recommend,
    sweep,
)


def _ev(chunk_id: int, section_path: str | None, question: str = "Some question?") -> Evidence:
    return Evidence(chunk_id, section_path, question, "answer", "returns", None, "general", 0.5, None)


ITEMS = [
    _ev(1, "Policy > Delivery"),
    _ev(2, None, "Can I pay with PayPal?"),
    _ev(3, "Policy > Return window"),
    _ev(4, "Manual > Handling returns"),
]


def test_rank_and_rr():
    assert rank_of(ITEMS, "Return window") == 3
    # ch03 rule: |-separated fragments, case-insensitive; mined chunks match on their first question line.
    assert rank_of(ITEMS, "nothing here|pay with paypal") == 2
    assert rank_of(ITEMS, "warranty") is None

    score = case_retrieval([ITEMS], ["Return window"])
    assert score == RetrievalScore(recall5_all=True, recall10_all=True, recall10_any=True, rr=pytest.approx(1 / 3))
    miss = case_retrieval([ITEMS], ["warranty"])
    assert miss == RetrievalScore(False, False, False, 0.0)


def test_rank_beyond_five_counts_for_recall10_only():
    items = [_ev(i, f"Other {i}") for i in range(1, 7)] + [_ev(7, "Policy > Refunds")]
    score = case_retrieval([items], ["refunds"])
    assert (score.recall5_all, score.recall10_all, score.rr) == (False, True, pytest.approx(1 / 7))


def test_multi_sub_all_vs_any():
    # E case: one sub-question hit at rank 2, the other missed -> not "all", but "any"; rr = best first hit.
    score = case_retrieval([ITEMS, ITEMS], ["pay with paypal", "warranty"])
    assert score == RetrievalScore(recall5_all=False, recall10_all=False, recall10_any=True, rr=0.5)

    both = case_retrieval([ITEMS, ITEMS[::-1]], ["Return window", "Handling returns"])
    # second list is reversed: "Handling returns" sits at rank 1 there -> rr 1.0
    assert both == RetrievalScore(True, True, True, 1.0)

    # Several expect elements on one query (non-E): the same items list repeated per element.
    same = case_retrieval([ITEMS] * 2, ["Delivery", "Handling returns"])
    assert same == RetrievalScore(True, True, True, 1.0)


def test_case_retrieval_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        case_retrieval([ITEMS], ["a", "b"])


def test_aggregate():
    scores = [
        RetrievalScore(True, True, True, 1.0),
        RetrievalScore(False, True, True, 0.25),
        RetrievalScore(False, False, True, 0.5),
        RetrievalScore(False, False, False, 0.0),
    ]
    agg = aggregate(scores)
    assert agg == {
        "n": 4,
        "recall5": 0.25,
        "recall10": 0.5,
        "recall10_any": 0.75,
        "mrr": pytest.approx(0.4375),
    }
    assert aggregate([]) == {"n": 0, "recall5": None, "recall10": None, "recall10_any": None, "mrr": None}


def test_sweep_and_recommend():
    in_kb = [0.15, 0.35] + [0.9] * 18
    out = [0.05, 0.12, 0.25, 0.28]
    rows = sweep(in_kb, out, [0.1, 0.2, 0.3, 0.4])
    assert rows == [
        SweepRow(0.1, 0.25, 0.0),
        SweepRow(0.2, 0.5, 0.05),
        SweepRow(0.3, 1.0, 0.05),
        SweepRow(0.4, 1.0, 0.1),
    ]
    # 0.4 blocks as much but refuses 10% of in-KB questions: not eligible.
    assert recommend(rows) == 0.3


def test_recommend_tie_goes_to_lower_threshold():
    rows = sweep([0.15, 0.35] + [0.9] * 18, [0.05, 0.12, 0.18], [0.1, 0.2, 0.3])
    assert [r.block_rate for r in rows] == [pytest.approx(1 / 3), 1.0, 1.0]
    assert recommend(rows) == 0.2


def test_recommend_without_eligible_threshold_takes_lowest_false_refusal():
    rows = [SweepRow(0.1, 0.5, 0.2), SweepRow(0.2, 0.9, 0.3)]
    assert recommend(rows) == 0.1


def test_citation_valid():
    numbers = set(range(1, 11))
    assert citation_valid("Refunds take 5-7 days [3]. You can pay by PayPal [10].", numbers)
    assert citation_valid("No citations at all.", numbers)
    assert not citation_valid("... [3] ... [12]", numbers)
    assert not citation_valid("Combined [2, 11].", numbers)
    assert citation_valid("Combined [2, 4].", numbers)
    assert not citation_valid("Anything [1].", set())
