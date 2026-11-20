"""Query-expansion effect eval (spec 7 / 12.2): `run(rewrite=True)` against resolver -> expander -> `run_many`.

    uv run python -m evals.run_expand_eval [--concurrency 3]

Needs the Docker MySQL + Milvus, the built KB and the GPU models (loaded in-process); costs API calls.

Case selection (existing fields of evals/rag_cases.jsonl only): `bucket` in A_policy / C_colloquial / E_multi, a
non-empty `expect` list, and a `query` that matches REFUND_TOPIC (refund, return, money back, cash back, send back,
give it back, exchange, swap, warranty, damaged, wrong, in pieces, smashed, cancel, lost, missing). Out-of-KB (D)
and product-model (B) buckets are left out. E_multi cases use their full `query` (not the sub-queries), because
the online path sends one standardized question.

Arm A (ch04 baseline): `pipeline.run(query, rewrite=True)`.
Arm B (ch06 path): resolver(query, no history) -> expander(standard question, no entity hints) -> `run_many`.
Both arms use the production gate / hybrid_rerank and the same rerank_top_k. Metrics per arm, using the ch03 match
rule (`rank_of`): Recall@5 and Recall@10 (every `expect` element within the top k) and Hit@1 (the top-1 item
matches any `expect` element). Verdict: PASS when arm B's Hit@1 is not lower than arm A's (no hard threshold on
recall); otherwise exit code 1. Writes evals/reports/expand-<timestamp>.md (gitignored).
"""

import argparse
import asyncio
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.graph.resolve import build_resolver, format_history
from app.knowledge.pipeline import PipelineResult
from app.knowledge.query import build_expander
from evals.rag_metrics import case_retrieval, rank_of

CASES = Path(__file__).parent / "rag_cases.jsonl"
REPORTS = Path(__file__).parent / "reports"
BUCKETS = ("A_policy", "C_colloquial", "E_multi")
REFUND_TOPIC = re.compile(
    r"refund|return|money back|cash back|send back|give it back|exchange|swap|warrant|damaged|wrong|"
    r"in pieces|smashed|cancel|lost|missing",
    re.IGNORECASE,
)


@dataclass
class Arm:
    ranks: list[int | None]
    recall5: bool
    recall10: bool
    hit1: bool
    top: list[str]


def select_cases(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["bucket"] in BUCKETS and r["expect"] and REFUND_TOPIC.search(r["query"])]


def score(result: PipelineResult, expect: list[str]) -> Arm:
    items = result.items
    s = case_retrieval([items] * len(expect), expect)
    ranks = [rank_of(items, e) for e in expect]
    top = [(e.section_path or e.question) for e in items[:3]]
    return Arm(ranks, s.recall5_all, s.recall10_all, any(r == 1 for r in ranks), top)


def rate(arms: list[Arm], field: str) -> float:
    return sum(getattr(a, field) for a in arms) / len(arms)


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=3)
    args = parser.parse_args()

    settings = get_settings()
    cases = select_cases([json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()])
    print(f"model: {settings.llm_model}; selected {len(cases)} refund / after-sales cases")

    from evals.harness import build_real_pipeline

    try:
        pipeline, engine = build_real_pipeline(settings)  # exits when Milvus is down or empty
    except SystemExit as exc:
        print(f"not run: knowledge backends unavailable ({exc})")
        return 2
    except Exception as exc:
        print(f"not run: knowledge backends unavailable ({type(exc).__name__})")
        return 2

    resolve = build_resolver(
        get_chat_model(settings, temperature=0),
        settings.llm_structured_output_method,
        timeout=settings.resolve_timeout_seconds,
    )
    expand = build_expander(  # spec 7.1: temperature 0.3, as in app/api/deps.py
        get_chat_model(settings, temperature=0.3),
        settings.llm_structured_output_method,
        timeout=settings.expand_timeout_seconds,
        count=settings.expand_query_count,
    )
    sem = asyncio.Semaphore(args.concurrency)

    async def one(case: dict) -> dict:
        async with sem:
            try:
                base = score(await pipeline.run(case["query"], rewrite=True), case["expect"])
                standard, resolve_err = await resolve(case["query"], format_history([]))
                queries = await expand(standard, [])
                many = score(await pipeline.run_many(standard, queries), case["expect"])
            except Exception as exc:
                return {"case": case, "error": type(exc).__name__}
        return {"case": case, "base": base, "many": many, "standard": standard, "queries": queries, "resolve_err": resolve_err}

    try:
        results = await asyncio.gather(*(one(c) for c in cases))
    finally:
        await engine.dispose()

    failed = [r for r in results if "error" in r]
    done = [r for r in results if "error" not in r]
    if not done:
        print(f"not run: every case failed ({[r['error'] for r in failed][:3]})")
        return 2
    base = [r["base"] for r in done]
    many = [r["many"] for r in done]
    expand_empty = sum(not r["queries"] for r in done)
    resolve_errors = sum(r["resolve_err"] is not None for r in done)
    cols = (("Recall@5", "recall5"), ("Recall@10", "recall10"), ("Hit@1", "hit1"))
    verdict = rate(many, "hit1") >= rate(base, "hit1")

    print(f"\ncases scored: {len(done)} (errors: {len(failed)}); expander returned nothing: {expand_empty}; resolver errors: {resolve_errors}")
    print(f"{'':<28}" + "".join(f"{name:>11}" for name, _ in cols))
    print(f"{'run(rewrite=True)':<28}" + "".join(f"{rate(base, f):>11.3f}" for _, f in cols))
    print(f"{'resolve+expand+run_many':<28}" + "".join(f"{rate(many, f):>11.3f}" for _, f in cols))
    print("RESULT:", "PASS (Hit@1 not lower)" if verdict else "FAIL (Hit@1 dropped)")

    changed = [r for r in done if (r["base"].hit1, r["base"].recall5) != (r["many"].hit1, r["many"].recall5)]
    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report = [
        f"# Expansion eval {stamp}",
        "",
        f"model: {settings.llm_model}  cases: {len(done)} of {len(cases)} selected (errors {len(failed)})  "
        f"expander returned nothing: {expand_empty}  resolver errors: {resolve_errors}",
        "",
        "| arm | " + " | ".join(name for name, _ in cols) + " |",
        "|---|" + "---|" * len(cols),
        "| run(rewrite=True) | " + " | ".join(f"{rate(base, f):.3f}" for _, f in cols) + " |",
        "| resolve + expand + run_many | " + " | ".join(f"{rate(many, f):.3f}" for _, f in cols) + " |",
        "",
        f"verdict: {'PASS' if verdict else 'FAIL'} (run_many Hit@1 must not be lower than run)",
        "",
        "## Cases where the arms differ (Hit@1 or Recall@5)",
        *(
            [
                f"- {r['case']['id']} {r['case']['query']!r}: run ranks {r['base'].ranks} -> run_many ranks {r['many'].ranks}; "
                f"standard {r['standard']!r}; queries {r['queries']}; run top {r['base'].top}; run_many top {r['many'].top}"
                for r in changed
            ]
            or ["none"]
        ),
        "",
        "## Errors",
        *([f"- {r['case']['id']}: {r['error']}" for r in failed] or ["none"]),
        "",
    ]
    path = REPORTS / f"expand-{stamp}.md"
    path.write_text("\n".join(report), encoding="utf-8")
    print(f"report: {path}")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
