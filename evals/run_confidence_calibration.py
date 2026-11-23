"""Chapter 9 calibration of the multi-signal `evidence_confidence` on the ch04 eval set.

    uv run python -m evals.run_confidence_calibration [--concurrency 4]

Needs the Docker MySQL + Milvus, the built KB and the GPU models. Each case's whole `query` (E cases too) goes
through the real `RetrievalPipeline.run(query, rewrite=True, gate=False)` once (the rewrite is an LLM call); the
hybrid_rerank scores and the top-1 key flag are cached, then the grid (weights at step 0.1 summing to 1 x thresholds
x item floors) is evaluated offline on the cached scores.

Selection: false refusal <= 5% with the highest D block rate; ties go to fewer non-zero weights, then the
lower threshold. No eligible combination -> the lowest false refusal (FALLBACK).

Writes evals/reports/confidence-<YYYYmmdd-HHMMSS>.md and .json.
"""

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from itertools import product
from pathlib import Path

from app.core.config import get_settings
from app.knowledge.confidence import ConfidencePolicy, evidence_confidence, is_sufficient
from evals.rag_metrics import D_BUCKET, MAX_FALSE_REFUSAL, THRESHOLDS, SweepRow

REPORTS = Path(__file__).parent / "reports"
ITEM_FLOORS = (0.05, 0.1, 0.2)


@dataclass(frozen=True)
class CaseScores:
    id: str
    bucket: str
    rerank_scores: list[float]  # descending, as the pipeline returns them
    top1_key: bool


@dataclass(frozen=True)
class GridRow:
    policy: ConfidencePolicy
    block_rate: float  # D cases refused
    false_refusal_rate: float  # in-KB cases refused


@dataclass(frozen=True)
class CalibrationResult:
    best: ConfidencePolicy
    block_rate: float
    false_refusal_rate: float
    fallback: bool
    legacy_row: SweepRow
    top: list[GridRow] = field(default_factory=list)


def _refused(c: CaseScores, policy: ConfidencePolicy) -> bool:
    return not is_sufficient(evidence_confidence(c.rerank_scores, c.top1_key, policy))


def _rates(cases: Sequence[CaseScores], policy: ConfidencePolicy) -> tuple[float, float]:
    d_total = d_blocked = k_total = k_blocked = 0
    for c in cases:
        refused = _refused(c, policy)
        if c.bucket == D_BUCKET:
            d_total += 1
            d_blocked += refused
        else:
            k_total += 1
            k_blocked += refused
    return (d_blocked / d_total if d_total else 0.0, k_blocked / k_total if k_total else 0.0)


def weight_grid(step: float) -> list[tuple[float, float, float, float]]:
    n = round(1 / step)
    return [
        tuple(round(i * step, 10) for i in (a, b, c, n - a - b - c))
        for a, b, c in product(range(n + 1), repeat=3)
        if a + b + c <= n
    ]


def _simplicity(row: GridRow) -> tuple:
    p = row.policy
    weights = (p.w_top1, p.w_count, p.w_margin, p.w_key)
    # fewer non-zero weights, lower threshold, lower item floor, then the weight order top1 > count > margin > key
    return (sum(w > 0 for w in weights), p.threshold, p.min_item_score, tuple(-w for w in weights))


def grid_search(
    cases: Sequence[CaseScores],
    *,
    weight_step: float = 0.1,
    thresholds: Sequence[float] = THRESHOLDS,
    item_floors: Sequence[float] = ITEM_FLOORS,
    legacy_threshold: float = 0.05,
) -> CalibrationResult:
    rows: list[GridRow] = []
    for (w1, w2, w3, w4), floor, t in product(weight_grid(weight_step), item_floors, thresholds):
        policy = ConfidencePolicy(w1, w2, w3, w4, min_item_score=floor, threshold=t)
        block, refusal = _rates(cases, policy)
        rows.append(GridRow(policy, block, refusal))

    eligible = [r for r in rows if r.false_refusal_rate <= MAX_FALSE_REFUSAL + 1e-9]
    if eligible:
        ranked = sorted(eligible, key=lambda r: (-r.block_rate, _simplicity(r)))
    else:
        ranked = sorted(rows, key=lambda r: (r.false_refusal_rate, -r.block_rate, _simplicity(r)))
    best = ranked[0]
    legacy_block, legacy_refusal = _rates(cases, ConfidencePolicy.legacy(legacy_threshold))
    return CalibrationResult(
        best.policy,
        best.block_rate,
        best.false_refusal_rate,
        fallback=not eligible,
        legacy_row=SweepRow(legacy_threshold, legacy_block, legacy_refusal),
        top=ranked[:10],
    )


def bucket_refusals(cases: Sequence[CaseScores], policy: ConfidencePolicy) -> dict[str, tuple[int, int, list[str]]]:
    """bucket -> (refused, total, refused case ids)."""
    out: dict[str, list] = defaultdict(lambda: [0, 0, []])
    for c in cases:
        entry = out[c.bucket]
        entry[1] += 1
        if _refused(c, policy):
            entry[0] += 1
            entry[2].append(c.id)
    return {b: (v[0], v[1], v[2]) for b, v in sorted(out.items())}


# ---------------------------------------------------------------- report


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _policy_cells(p: ConfidencePolicy) -> str:
    return f"{p.w_top1:.1f} | {p.w_count:.1f} | {p.w_margin:.1f} | {p.w_key:.1f} | {p.min_item_score} | {p.threshold}"


def _bucket_table(title: str, cases: list[CaseScores], policy: ConfidencePolicy) -> list[str]:
    lines = ["", title, "", "| bucket | refused / total | refused ids |", "|---|---|---|"]
    for bucket, (refused, total, ids) in bucket_refusals(cases, policy).items():
        lines.append(f"| {bucket} | {refused} / {total} | {', '.join(ids) or '-'} |")
    return lines


def build_report(cases: list[CaseScores], result: CalibrationResult, meta: dict) -> str:
    n_d = sum(c.bucket == D_BUCKET for c in cases)
    legacy = result.legacy_row
    note = "  (FALLBACK: no combination met the cap, lowest false refusal chosen)" if result.fallback else ""
    lines = [
        f"# evidence_confidence calibration {meta['timestamp']}",
        "",
        f"- cases: {len(cases)} ({n_d} out-of-KB, {len(cases) - n_d} in-KB); whole-query retrieval, hybrid_rerank, rewrite on",
        f"- grid: {meta['grid_size']} combinations (weights step 0.1 x thresholds 0.05-0.80 x item floors {list(ITEM_FLOORS)})",
        f"- false refusal cap: {_pct(MAX_FALSE_REFUSAL)}; elapsed {meta['elapsed_seconds']:.0f}s",
        "",
        "## Recommended" + note,
        "",
        "| w_top1 | w_count | w_margin | w_key | min_item_score | threshold | D block | false refusal |",
        "|---|---|---|---|---|---|---|---|",
        f"| {_policy_cells(result.best)} | {_pct(result.block_rate)} | {_pct(result.false_refusal_rate)} |",
        "",
        "## Legacy (top-1 >= threshold)",
        "",
        "| threshold | D block | false refusal |",
        "|---|---|---|",
        f"| {legacy.threshold} | {_pct(legacy.block_rate)} | {_pct(legacy.false_refusal_rate)} |",
        "",
        "## Top 10 combinations",
        "",
        "| # | w_top1 | w_count | w_margin | w_key | min_item_score | threshold | D block | false refusal |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(result.top, start=1):
        lines.append(f"| {i} | {_policy_cells(r.policy)} | {_pct(r.block_rate)} | {_pct(r.false_refusal_rate)} |")
    lines += _bucket_table("## Per-bucket refusals, recommended policy", cases, result.best)
    lines += _bucket_table("## Per-bucket refusals, legacy", cases, ConfidencePolicy.legacy(legacy.threshold))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- CLI


async def collect(pipeline, cases: list[dict], concurrency: int) -> list[CaseScores]:
    sem = asyncio.Semaphore(concurrency)

    async def one(case: dict) -> CaseScores:
        async with sem:
            res = await pipeline.run(
                case["query"],
                product_category=case.get("product_category"),
                strategy="hybrid_rerank",
                rewrite=True,
                gate=False,
            )
        scores = [e.rerank_score for e in res.items if e.rerank_score is not None]
        return CaseScores(case["id"], case["bucket"], scores, bool(res.items and res.items[0].is_key_clause))

    return list(await asyncio.gather(*(one(c) for c in cases)))


async def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args(argv)

    from evals.harness import build_real_pipeline
    from evals.run_rag_eval import BUCKETS, load_cases

    settings = get_settings()
    cases = load_cases(BUCKETS, None)
    pipeline, engine = build_real_pipeline(settings)  # exits early when Milvus is down or empty
    started = time.monotonic()
    try:
        print(f"{len(cases)} cases, retrieving once each")
        scored = await collect(pipeline, cases, max(1, args.concurrency))
    finally:
        await engine.dispose()
    result = grid_search(scored)
    elapsed = time.monotonic() - started

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    grid_size = len(weight_grid(0.1)) * len(THRESHOLDS) * len(ITEM_FLOORS)
    meta = {"timestamp": stamp, "grid_size": grid_size, "elapsed_seconds": elapsed}
    md = build_report(scored, result, meta)
    REPORTS.mkdir(parents=True, exist_ok=True)
    md_path, json_path = REPORTS / f"confidence-{stamp}.md", REPORTS / f"confidence-{stamp}.json"
    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "meta": meta,
                "scores": [asdict(c) for c in scored],
                "best": asdict(result.best),
                "block_rate": result.block_rate,
                "false_refusal_rate": result.false_refusal_rate,
                "fallback": result.fallback,
                "legacy": asdict(result.legacy_row),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(md)
    print(f"report: {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
