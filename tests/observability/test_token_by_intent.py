from datetime import datetime, timezone
from types import SimpleNamespace

from scripts.lf_token_by_intent import TRACE_ROW_LIMIT, aggregate_by_intent, collect


def _tokens(i: int, o: int) -> dict:
    return {"input": i, "output": o, "total": i + o}


def test_aggregate_by_intent_sorts_and_shares():
    trace_tokens = {"t1": _tokens(100, 20), "t2": _tokens(300, 60), "t3": _tokens(50, 10), "t4": _tokens(200, 40)}
    trace_intent = {"t1": "faq", "t2": "order", "t3": "faq", "t4": "order"}
    rows = aggregate_by_intent(trace_tokens, trace_intent)
    assert [r["intent"] for r in rows] == ["order", "faq"]
    order, faq = rows
    assert (order["traces"], order["input"], order["output"], order["total"]) == (2, 500, 100, 600)
    assert order["avg_per_turn"] == 300
    assert faq["total"] == 180 and faq["avg_per_turn"] == 90
    assert order["share"] == 600 / 780
    assert abs(sum(r["share"] for r in rows) - 1) < 1e-9


def test_unknown_intent_bucket():
    rows = aggregate_by_intent({"t1": _tokens(10, 5), "t2": _tokens(1, 1)}, {"t1": "faq"})
    assert {r["intent"]: r["total"] for r in rows} == {"faq": 15, "unknown": 2}


def _stub_client(trace_count: int) -> SimpleNamespace:
    data = [
        {"traceId": f"t{i}", "sum_inputTokens": 2, "sum_outputTokens": 1, "sum_totalTokens": 3}
        for i in range(trace_count)
    ]
    metrics = SimpleNamespace(metrics=lambda query: SimpleNamespace(data=data))
    observations = SimpleNamespace(get_many=lambda **kw: SimpleNamespace(data=[], meta=None))
    return SimpleNamespace(api=SimpleNamespace(metrics=metrics, observations=observations))


def test_warns_when_trace_cap_reached():
    now = datetime.now(timezone.utc)
    rows, warning = collect(_stub_client(TRACE_ROW_LIMIT), now, now)
    assert warning and "truncated at 1000 traces" in warning
    assert rows[0]["traces"] == TRACE_ROW_LIMIT


def test_no_warning_below_trace_cap():
    now = datetime.now(timezone.utc)
    _, warning = collect(_stub_client(TRACE_ROW_LIMIT - 1), now, now)
    assert warning is None
