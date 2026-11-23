"""Token spend by intent, read back from Langfuse (ch09 spec: where does the money go).

    uv run python -m scripts.lf_token_by_intent --days 7

Metrics API v2 gives the summed tokens per trace (view observations, dimension traceId, top-N by total); the
Observations API v2 gives each trace's root span `chat_turn`, whose metadata carries the intent. The two are joined
here. Traces without an intent land in the `unknown` bucket. Prints a table and writes evals/reports/tokens-by-intent-<ts>.md.
"""

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.observability.langfuse import ROOT_SPAN_NAME

UNKNOWN = "unknown"
TRACE_ROW_LIMIT = 1000
PAGE_SIZE = 1000
REPORT_DIR = Path(__file__).resolve().parent.parent / "evals" / "reports"


def aggregate_by_intent(trace_tokens: dict[str, dict], trace_intent: dict[str, str]) -> list[dict]:
    """Sum per-trace tokens into per-intent rows, biggest spender first."""
    buckets: dict[str, dict] = {}
    for trace_id, tokens in trace_tokens.items():
        intent = trace_intent.get(trace_id) or UNKNOWN
        row = buckets.setdefault(intent, {"intent": intent, "traces": 0, "input": 0, "output": 0, "total": 0})
        row["traces"] += 1
        row["input"] += tokens.get("input", 0)
        row["output"] += tokens.get("output", 0)
        row["total"] += tokens.get("total", 0)
    grand_total = sum(r["total"] for r in buckets.values())
    rows = sorted(buckets.values(), key=lambda r: r["total"], reverse=True)
    for row in rows:
        row["avg_per_turn"] = row["total"] / row["traces"]
        row["share"] = row["total"] / grand_total if grand_total else 0.0
    return rows


def metrics_query(start: datetime, end: datetime) -> str:
    return json.dumps(
        {
            "view": "observations",
            "metrics": [
                {"measure": "inputTokens", "aggregation": "sum"},
                {"measure": "outputTokens", "aggregation": "sum"},
                {"measure": "totalTokens", "aggregation": "sum"},
            ],
            "dimensions": [{"field": "traceId"}],
            "filters": [],
            "fromTimestamp": start.isoformat(),
            "toTimestamp": end.isoformat(),
            "orderBy": [{"field": "sum_totalTokens", "direction": "desc"}],
            "config": {"row_limit": TRACE_ROW_LIMIT},
        }
    )


def fetch_trace_tokens(client: Any, start: datetime, end: datetime) -> dict[str, dict]:
    response = client.api.metrics.metrics(query=metrics_query(start, end))
    return {
        row["traceId"]: {
            "input": int(row.get("sum_inputTokens") or 0),
            "output": int(row.get("sum_outputTokens") or 0),
            "total": int(row.get("sum_totalTokens") or 0),
        }
        for row in response.data
    }


def fetch_trace_intent(client: Any, start: datetime, end: datetime) -> dict[str, str]:
    """trace id -> intent from the root `chat_turn` spans (cursor-paged)."""
    intents: dict[str, str] = {}
    cursor = None
    while True:
        page = client.api.observations.get_many(
            name=ROOT_SPAN_NAME,
            is_root_observation=True,
            from_start_time=start,
            to_start_time=end,
            fields="core,basic,metadata",
            limit=PAGE_SIZE,
            cursor=cursor,
        )
        for obs in page.data:
            intent = (obs.metadata or {}).get("intent")
            if obs.trace_id and intent:
                intents[obs.trace_id] = str(intent)
        cursor = page.meta.cursor if page.meta else None
        if not cursor or not page.data:
            return intents


def truncation_warning(trace_count: int) -> str | None:
    """The metrics query is capped; at the cap the cheapest traces are silently missing and shares skew."""
    if trace_count >= TRACE_ROW_LIMIT:
        return f"truncated at {TRACE_ROW_LIMIT} traces; shares cover the top {TRACE_ROW_LIMIT} only"
    return None


def collect(client: Any, start: datetime, end: datetime) -> tuple[list[dict], str | None]:
    trace_tokens = fetch_trace_tokens(client, start, end)
    rows = aggregate_by_intent(trace_tokens, fetch_trace_intent(client, start, end))
    return rows, truncation_warning(len(trace_tokens))


def render_table(rows: list[dict]) -> str:
    lines = [
        "| intent | traces | input | output | total | avg/turn | share |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['intent']} | {r['traces']} | {r['input']} | {r['output']} | {r['total']} "
            f"| {r['avg_per_turn']:.0f} | {r['share']:.1%} |"
        )
    return "\n".join(lines)


def main() -> None:
    from langfuse import Langfuse

    from app.core.config import get_settings

    parser = argparse.ArgumentParser(description="Token spend by intent from Langfuse")
    parser.add_argument("--days", type=int, default=7)
    days = parser.parse_args().days
    settings = get_settings()
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        raise SystemExit("LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are not set")
    client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_base_url,
    )
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    rows, warning = collect(client, start, end)
    table = render_table(rows)
    print(table)
    if warning:
        print(f"WARNING: {warning}", file=sys.stderr)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"tokens-by-intent-{datetime.now():%Y%m%d-%H%M%S}.md"
    window = f"Window (UTC): {start:%Y-%m-%dT%H:%M:%SZ} to {end:%Y-%m-%dT%H:%M:%SZ}"
    note = f"\n> WARNING: {warning}\n" if warning else ""
    path.write_text(f"# Token spend by intent (last {days} days)\n\n{window}\n{note}\n{table}\n", encoding="utf-8")
    print(f"report: {path}")


if __name__ == "__main__":
    main()
