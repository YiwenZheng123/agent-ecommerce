from evals.eval_trend import trend_rows


def _run(i, *, retrieval_only, recall5, faithfulness=None, refusal=None):
    return {
        "id": i,
        "created_at": f"2026-11-2{i} 10:00:00",
        "dataset_size": 10,
        "metrics": {
            "recall_at_5": recall5,
            "recall_at_10": recall5,
            "mrr": recall5,
            "faithfulness": faithfulness,
            "refusal_rate": refusal,
            "retrieval_only": retrieval_only,
        },
    }


def test_trend_marks_drop_against_same_kind():
    runs = [
        _run(1, retrieval_only=False, recall5=0.80, faithfulness=0.90, refusal=0.10),
        _run(2, retrieval_only=True, recall5=0.50),
        _run(3, retrieval_only=False, recall5=0.70, faithfulness=0.95, refusal=0.10),
    ]
    rows = trend_rows(runs)
    assert rows[0]["recall_at_5"] == "0.800"  # no earlier run of its kind: no mark
    assert rows[1]["recall_at_5"] == "0.500"  # the full run does not count as its predecessor
    assert rows[2]["recall_at_5"] == "0.700 ▼"  # vs run 1, not vs the retrieval-only run
    assert rows[2]["faithfulness"] == "0.950 ▲"
    assert rows[2]["refusal_rate"] == "0.100"  # unchanged


def test_trend_none_faithfulness_dash():
    rows = trend_rows([_run(1, retrieval_only=True, recall5=0.8), _run(2, retrieval_only=True, recall5=0.8)])
    assert rows[1]["faithfulness"] == "—"
    assert rows[1]["refusal_rate"] == "—"
    assert rows[1]["kind"] == "检索"


def test_trend_thresholds_are_inclusive():
    up = trend_rows([_run(1, retrieval_only=True, recall5=0.70), _run(2, retrieval_only=True, recall5=0.71)])
    down = trend_rows([_run(1, retrieval_only=True, recall5=0.71), _run(2, retrieval_only=True, recall5=0.70)])
    flat = trend_rows([_run(1, retrieval_only=True, recall5=0.70), _run(2, retrieval_only=True, recall5=0.705)])
    assert up[1]["recall_at_5"] == "0.710 ▲"
    assert down[1]["recall_at_5"] == "0.700 ▼"
    assert flat[1]["recall_at_5"] == "0.705"
