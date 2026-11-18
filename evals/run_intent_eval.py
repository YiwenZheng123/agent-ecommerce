"""Intent-classification eval against the real upstream (9 intents; spec 12.2).

Pass: overall accuracy >= 0.90, recall == 1.0 for `complaint` and `human`, precision >= 0.90 for `other`,
and JSON parse success (decision.error is None) == 1.0; otherwise exit code 1.

The classifier runs with min_confidence=0 so the raw intent is visible; the production confidence gate
(INTENT_MIN_CONFIDENCE -> other) is then applied here, and the pass criteria use the gated result.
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
from app.graph.resolve import format_history
from app.graph.state import INTENTS, OTHER
from app.prompts.intent import INTENT_PROMPT

CASES = Path(__file__).parent / "intent_cases.jsonl"
REPORTS = Path(__file__).parent / "reports"
ACCURACY_MIN = 0.90
OTHER_PRECISION_MIN = 0.90
PERFECT_RECALL = ("complaint", "human")
MIN_PER_CLASS = 10
MIN_TOTAL = 100
BUCKETS = (("<0.6", 0.0, 0.6), ("0.6-0.8", 0.6, 0.8), (">=0.8", 0.8, 1.01))
CONCURRENCY = 8
MIN_LEAK_LEN = 5  # shorter messages (e.g. a bare order number) legitimately occur in any prompt


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _confusion_table(confusion: Counter) -> list[str]:
    lines = ["| expected / got | " + " | ".join(INTENTS) + " |", "|---|" + "---|" * len(INTENTS)]
    for exp in INTENTS:
        lines.append(f"| {exp} | " + " | ".join(str(confusion[(exp, got)] or "") for got in INTENTS) + " |")
    return lines


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    print(f"model: {settings.llm_model}")
    gate = settings.intent_min_confidence
    classify = build_classifier(
        get_chat_model(settings, temperature=0),
        settings.llm_structured_output_method,
        timeout=settings.intent_timeout_seconds,
        min_confidence=0.0,
    )
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]

    counts = Counter(c["expect"] for c in cases)
    if len(cases) < MIN_TOTAL or any(counts[i] < MIN_PER_CLASS for i in INTENTS) or set(counts) - set(INTENTS):
        print(f"eval set too small or has bad labels: {len(cases)} cases, per class {dict(counts)}")
        return 1

    ids = [c["id"] for c in cases]
    keys = [(" ".join(c["message"].lower().split()), json.dumps(c["history"], ensure_ascii=False)) for c in cases]
    dup_ids = [i for i, n in Counter(ids).items() if n > 1]
    dup_msgs = [k[0] for k, n in Counter(keys).items() if n > 1]
    if dup_ids or dup_msgs:
        print(f"eval set has duplicate ids {dup_ids} or duplicate (message, history) pairs {dup_msgs}")
        return 1
    # Leakage guard: no eval message may appear verbatim in the prompt (examples must be worded differently).
    prompt_text = _norm(" ".join(m.prompt.template for m in INTENT_PROMPT.messages).replace("{{", "{").replace("}}", "}"))
    leaked = [c["id"] for c in cases if len(_norm(c["message"])) >= MIN_LEAK_LEN and _norm(c["message"]) in prompt_text]
    if leaked:
        print(f"eval messages appear verbatim in the intent prompt (reword the prompt examples): {leaked}")
        return 1
    chinese = sum(any("一" <= ch <= "鿿" for ch in c["message"]) for c in cases)

    sem = asyncio.Semaphore(CONCURRENCY)

    async def run(c: dict):
        async with sem:
            return await classify(c["message"], format_history(c["history"]))

    decisions = await asyncio.gather(*(run(c) for c in cases))

    confusion: Counter = Counter()  # gated intent, the production behaviour
    raw_confusion: Counter = Counter()  # before the confidence gate
    totals: Counter = Counter()
    hits: Counter = Counter()
    bucket_n: Counter = Counter()
    bucket_ok: Counter = Counter()
    raw_ok = parse_ok = 0
    misses: list[str] = []
    for c, d in zip(cases, decisions):
        parse_ok += d.error is None
        got = d.intent if d.error is None and d.confidence >= gate else OTHER
        raw_ok += d.intent == c["expect"]
        ok = got == c["expect"]
        totals[c["expect"]] += 1
        hits[c["expect"]] += ok
        confusion[(c["expect"], got)] += 1
        raw_confusion[(c["expect"], d.intent)] += 1
        for name, lo, hi in BUCKETS:
            if d.error is None and lo <= d.confidence < hi:
                bucket_n[name] += 1
                bucket_ok[name] += d.intent == c["expect"]  # raw correctness: shows what the gate would cost
        if not ok:
            hist = format_history(c["history"]).replace("\n", " / ")
            misses.append(
                f"{c['id']}: expected {c['expect']}, got {got} (raw {d.intent}, conf {d.confidence:.2f}, err {d.error})"
                f" | {c['message']!r} | history: {hist!r}"
            )
            print(f"[FAIL] {misses[-1]}")

    total = len(cases)
    accuracy = sum(hits.values()) / total
    parse_rate = parse_ok / total
    recalls = {i: hits[i] / totals[i] for i in INTENTS if totals[i]}
    predicted = Counter({i: sum(confusion[(e, i)] for e in INTENTS) for i in INTENTS})
    precisions = {i: (hits[i] / predicted[i] if predicted[i] else 0.0) for i in INTENTS}
    checks = {
        f"accuracy >= {ACCURACY_MIN}": accuracy >= ACCURACY_MIN,
        **{f"{i} recall == 1.0": recalls[i] == 1.0 for i in PERFECT_RECALL},
        f"other precision >= {OTHER_PRECISION_MIN}": precisions[OTHER] >= OTHER_PRECISION_MIN,
        "JSON parse rate == 1.0": parse_rate == 1.0,
    }
    ok = all(checks.values())

    print(f"\nintent accuracy (gate {gate}): {sum(hits.values())}/{total} = {accuracy:.3f}; raw (no gate) {raw_ok}/{total}")
    print(f"Chinese share: {chinese}/{total} = {chinese / total:.0%}")
    print(f"JSON parse rate: {parse_ok}/{total} = {parse_rate:.3f}")
    for i, r in recalls.items():
        print(f"  {i:<16}recall {hits[i]}/{totals[i]} = {r:.2f}   precision {hits[i]}/{predicted[i]} = {precisions[i]:.2f}")
    for name, passed in checks.items():
        print(f"  [{'ok' if passed else 'FAIL'}] {name}")
    print("RESULT:", "PASS" if ok else "FAIL")

    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report = [
        f"# Intent eval {stamp}",
        "",
        f"model: {settings.llm_model}  method: {settings.llm_structured_output_method}  gate: {gate}  cases: {total}  Chinese: {chinese}/{total} = {chinese / total:.0%}",
        f"accuracy: {sum(hits.values())}/{total} = {accuracy:.3f} (raw, no gate: {raw_ok}/{total}); result: {'PASS' if ok else 'FAIL'}",
        f"JSON parse rate: {parse_ok}/{total} = {parse_rate:.3f}",
        "",
        "## Pass criteria",
        *[f"- [{'x' if passed else ' '}] {name}" for name, passed in checks.items()],
        "",
        "## Recall and precision (after the confidence gate)",
        *[
            f"- {i}: recall {hits[i]}/{totals[i]} = {recalls[i]:.2f}; precision {hits[i]}/{predicted[i]} = {precisions[i]:.2f}"
            for i in recalls
        ],
        "",
        "## Accuracy by confidence bucket (raw intent vs label, before the gate)",
        *[
            f"- {name}: {bucket_ok[name]}/{bucket_n[name]}"
            + (f" = {bucket_ok[name] / bucket_n[name]:.2f}" if bucket_n[name] else "")
            for name, _, _ in BUCKETS
        ],
        "",
        "## Confusion matrix (after the gate; rows expected, columns got)",
        *_confusion_table(confusion),
        "",
        "## Confusion matrix (raw, before the gate)",
        *_confusion_table(raw_confusion),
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
