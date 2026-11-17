import pytest

from app.knowledge.pipeline import Evidence
from evals.rag_metrics import (
    CaseRecord,
    GenerationRecord,
    Recommendation,
    RetrievalRecord,
    RetrievalScore,
    SweepRow,
    aggregate,
    case_retrieval,
    citation_valid,
    generation_metrics,
    promise_scope,
    rank_of,
    recommend,
    recommend_detail,
    sweep,
    threshold_sweep,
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


def test_recommendation_says_when_fallback_was_used():
    ok = recommend_detail(sweep([0.15, 0.35] + [0.9] * 18, [0.05, 0.12, 0.25, 0.28], [0.1, 0.2, 0.3, 0.4]))
    assert ok == Recommendation(0.3, fallback=False)
    none_eligible = recommend_detail([SweepRow(0.1, 0.5, 0.2), SweepRow(0.2, 0.9, 0.3)])
    assert none_eligible == Recommendation(0.1, fallback=True)


# ---- generation denominators, promise scope, sweep input (exact values)


def _case(cid: str, bucket: str, query: str = "q") -> dict:
    return {"id": cid, "bucket": bucket, "difficulty": "easy", "query": query, "expect": []}


def _gen(cid, bucket, query, **g) -> CaseRecord:
    return CaseRecord(_case(cid, bucket, query), generation={"hybrid_rerank": GenerationRecord(**g)})


GEN_RECS = [
    # answered, faithful, refund question in A -> promise checked, violated
    _gen("A01", "A_policy", "How long does a refund take?", status="answered", faq_calls=1,
         faithful=True, citation_valid=True, promise_violation=True),
    # answered, unfaithful, bad citation; payment question -> outside the promise scope
    _gen("A02", "A_policy", "Which payment methods do you accept?", status="answered", faq_calls=1,
         faithful=False, citation_valid=False, promise_violation=True),
    # fully refused in-KB case: false refusal, not judged
    _gen("B01", "B_model", "Is the K8 waterproof?", status="refused", faq_calls=1, refused_calls=1),
    # E partial refusal: counts as a false refusal and as answered; delivery question -> promise checked
    _gen("E01", "E_multi", "What is your return policy and how long does delivery take?", status="answered",
         faq_calls=2, refused_calls=1, faithful=True, citation_valid=True, promise_violation=False),
    _gen("D01", "D_out_of_kb", "Do you offer store pickup?", status="refused", faq_calls=1, refused_calls=1),
    # D answered (and fabricated): not refused, judged; D is outside the promise scope
    _gen("D02", "D_out_of_kb", "Do you deliver to the moon?", status="answered", faq_calls=1,
         faithful=False, citation_valid=True, promise_violation=True),
    _gen("C01", "C_colloquial", "cancel it pls", status="not_retrieved"),
    _gen("C02", "C_colloquial", "where is my refund", status="error", error="boom"),
]


def test_generation_metrics_denominators():
    m = generation_metrics(GEN_RECS, "hybrid_rerank")
    assert m == {
        "judged": 4,  # A01 A02 E01 D02: refused / not-retrieved / error cases are not in the denominator
        "faithfulness": 0.5,  # A01 E01 of 4
        "citation_validity": 0.75,  # A02 invalid
        "d_refusal": 0.5,  # D01 of D01 D02
        "false_refusal": 0.5,  # B01 E01 of A01 A02 B01 E01 (not-retrieved and errors excluded)
        "e_partial_refusal": 1,
        "promise_checked": 2,  # A01 (refund), E01 (delivery)
        "promise_violations": 1,  # A01; A02 and D02 are out of scope
        "not_retrieved": 1,
        "errors": 1,
    }
    assert generation_metrics(GEN_RECS, "dense")["judged"] == 0
    assert generation_metrics(GEN_RECS, "dense")["faithfulness"] is None


def test_promise_scope():
    assert promise_scope(_case("A01", "A_policy", "How long does a refund take?"))
    assert promise_scope(_case("E01", "E_multi", "Return policy, and when will it arrive?"))
    assert promise_scope(_case("A09", "A_policy", "Do you ship to Hawaii?"))
    assert not promise_scope(_case("A03", "A_policy", "Which payment methods do you accept?"))
    assert not promise_scope(_case("B01", "B_model", "Can I get a refund on the K8?"))
    assert not promise_scope(_case("C01", "C_colloquial", "where is my refund"))
    assert not promise_scope(_case("D01", "D_out_of_kb", "Do you deliver to the moon?"))


def _ret(cid: str, bucket: str, top: float | None, strategy: str = "hybrid_rerank") -> CaseRecord:
    return CaseRecord(
        _case(cid, bucket), retrieval={strategy: RetrievalRecord(score=None, ranks=[], top_score=top, top_sections=[])}
    )


def test_threshold_sweep_splits_in_kb_and_d():
    recs = [
        _ret("A01", "A_policy", 0.9),
        _ret("E01", "E_multi", 0.8),
        _ret("D01", "D_out_of_kb", 0.1),
        _ret("D02", "D_out_of_kb", 0.2),
        _ret("B01", "B_model", 0.01, strategy="dense"),  # no hybrid_rerank result: ignored
    ]
    result = threshold_sweep(recs, [0.1, 0.25, 0.85])
    assert (result["n_in_kb"], result["n_out"]) == (2, 2)
    assert result["rows"] == [
        {"threshold": 0.1, "block_rate": 0.0, "false_refusal_rate": 0.0},
        {"threshold": 0.25, "block_rate": 1.0, "false_refusal_rate": 0.0},
        {"threshold": 0.85, "block_rate": 1.0, "false_refusal_rate": 0.5},
    ]
    assert (result["recommended"], result["fallback"]) == (0.25, False)


def test_threshold_sweep_no_score_counts_as_zero_and_flags_fallback():
    recs = [_ret("A01", "A_policy", 0.9), _ret("A02", "A_policy", None), _ret("D01", "D_out_of_kb", 0.1)]
    result = threshold_sweep(recs, [0.05, 0.5, 0.95])
    # A02 has no item (score 0.0) -> refused at every threshold: 1/2 > 5%, so the fallback picks the lowest
    assert [r["false_refusal_rate"] for r in result["rows"]] == [0.5, 0.5, 1.0]
    assert (result["recommended"], result["fallback"]) == (0.05, True)


def test_threshold_sweep_needs_both_sides():
    assert threshold_sweep([_ret("A01", "A_policy", 0.9)], [0.1]) is None
    assert threshold_sweep([_ret("D01", "D_out_of_kb", 0.1)], [0.1]) is None
