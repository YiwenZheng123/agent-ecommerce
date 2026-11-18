"""Intent-classification eval against the real upstream.

Pass: overall accuracy >= 0.90 AND recall == 1.0 for `complaint` and `chitchat`; otherwise exit code 1.
Writes evals/reports/intent-<timestamp>.md (gitignored).
"""

import asyncio
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.graph.intent import build_classifier
from app.graph.state import INTENTS

CASES = Path(__file__).parent / "intent_cases.jsonl"
REPORTS = Path(__file__).parent / "reports"
THRESHOLD = 0.9
MIN_PER_CLASS = 10
MIN_TOTAL = 70
PERFECT_RECALL = ("complaint", "chitchat")
LABELS = INTENTS


def _confusion_table(confusion: Counter) -> list[str]:
    lines = ["| expected / got | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for exp in INTENTS:
        lines.append(f"| {exp} | " + " | ".join(str(confusion[(exp, got)] or "") for got in LABELS) + " |")
    return lines


async def main() -> int:
    settings = get_settings()
    print(f"model: {settings.llm_model}")
    classify = build_classifier(
        get_chat_model(settings, temperature=0),
        settings.llm_structured_output_method,
        timeout=settings.intent_timeout_seconds,
        min_confidence=settings.intent_min_confidence,
    )
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]

    counts = Counter(c["expect"] for c in cases)
    if len(cases) < MIN_TOTAL or any(counts[i] < MIN_PER_CLASS for i in INTENTS) or set(counts) - set(INTENTS):
        print(f"eval set too small or has bad labels: {len(cases)} cases, per class {dict(counts)}")
        return 1

    confusion: Counter = Counter()
    totals: Counter = Counter()
    hits: Counter = Counter()
    misses: list[str] = []
    for c in cases:
        got = (await classify(c["message"], "")).intent
        ok = got == c["expect"]
        totals[c["expect"]] += 1
        hits[c["expect"]] += ok
        confusion[(c["expect"], got)] += 1
        if not ok:
            misses.append(f"{c['id']}: expected {c['expect']}, got {got}  | {c['message']!r} (prev: {c['prev_ai_message']!r})")
            print(f"[FAIL] {misses[-1]}")

    total = sum(totals.values())
    accuracy = sum(hits.values()) / total
    recalls = {i: hits[i] / totals[i] for i in INTENTS if totals[i]}
    predicted = Counter({i: sum(confusion[(e, i)] for e in INTENTS) for i in INTENTS})
    precisions = {i: (hits[i] / predicted[i] if predicted[i] else 0.0) for i in INTENTS}
    print(f"\nintent accuracy: {sum(hits.values())}/{total} = {accuracy:.3f} (threshold {THRESHOLD})")
    for i, r in recalls.items():
        print(f"  {i:<16}recall {hits[i]}/{totals[i]} = {r:.2f}   precision {hits[i]}/{predicted[i]} = {precisions[i]:.2f}")
    ok = accuracy >= THRESHOLD and all(recalls.get(i, 0) == 1.0 for i in PERFECT_RECALL)
    print("RESULT:", "PASS" if ok else "FAIL")

    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report = [
        f"# Intent eval {stamp}",
        "",
        f"model: {settings.llm_model}  method: {settings.llm_structured_output_method}",
        f"accuracy: {sum(hits.values())}/{total} = {accuracy:.3f} (threshold {THRESHOLD}); result: {'PASS' if ok else 'FAIL'}",
        "",
        "## Recall and precision",
        *[
            f"- {i}: recall {hits[i]}/{totals[i]} = {recalls[i]:.2f}; precision {hits[i]}/{predicted[i]} = {precisions[i]:.2f}"
            for i in recalls
        ],
        "",
        "## Confusion matrix",
        *_confusion_table(confusion),
        "",
        "## Misses",
        *([f"- {m}" for m in misses] or ["none"]),
        "",
    ]
    path = REPORTS / f"intent-{stamp}.md"
    path.write_text("\n".join(report), encoding="utf-8")
    print(f"report: {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
