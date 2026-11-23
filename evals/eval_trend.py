"""Trend table over the eval_runs history (spec 5).

    uv run python -m evals.eval_trend

Each metric is compared with the previous run of the same kind (full vs retrieval-only), because a retrieval-only
run has no generation metrics and a full run's Recall must not be judged against a cheaper run.
"""

import asyncio
import sys
from typing import Any

THRESHOLD = 0.01
METRICS = ("recall_at_5", "recall_at_10", "mrr", "faithfulness", "refusal_rate")
DASH = "—"
FULL, RETRIEVAL = "全量", "检索"


def _cell(value: float | None, previous: float | None) -> str:
    if value is None:
        return DASH
    text = f"{value:.3f}"
    if previous is None:
        return text
    delta = round(value - previous, 6)  # 0.71 - 0.70 must count as exactly +0.01
    if delta <= -THRESHOLD:
        return f"{text} ▼"
    if delta >= THRESHOLD:
        return f"{text} ▲"
    return text


def trend_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One display row per run, in the given (ascending) order."""
    last_of_kind: dict[bool, dict[str, Any]] = {}
    rows = []
    for run in runs:
        metrics = run["metrics"]
        kind = bool(metrics.get("retrieval_only"))
        previous = last_of_kind.get(kind, {})
        row = {
            "id": run.get("id"),
            "created_at": str(run.get("created_at", "")),
            "kind": RETRIEVAL if kind else FULL,
            "dataset_size": run.get("dataset_size"),
        }
        for name in METRICS:
            row[name] = _cell(metrics.get(name), previous.get(name))
        rows.append(row)
        last_of_kind[kind] = metrics
    return rows


def render(rows: list[dict[str, Any]]) -> str:
    columns = ["id", "created_at", "kind", "dataset_size", *METRICS]
    table = [[str(r[c]) for c in columns] for r in rows]
    widths = [max(len(c), *(len(line[i]) for line in table)) for i, c in enumerate(columns)] if table else []
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths))]
    lines += ["  ".join(cell.ljust(w) for cell, w in zip(line, widths)) for line in table]
    return "\n".join(lines) if table else "no eval runs yet"


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from app.core.config import get_settings
    from app.db.engine import create_engine_from_url, make_session_factory
    from app.repositories.review import ReviewRepository

    engine = create_engine_from_url(get_settings().database_url)
    try:
        runs = await ReviewRepository(make_session_factory(engine)).eval_runs()
    finally:
        await engine.dispose()
    print(render(trend_rows(runs)))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
