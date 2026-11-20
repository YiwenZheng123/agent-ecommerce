"""Coreference-resolution eval against the real upstream (spec 5 / 12.2).

Cases (evals/resolve_cases.jsonl): {id, history, message, must_contain, must_not_contain, kind}.
Scoring is a case-insensitive substring match on the resolved message; a `must_contain` item may list
alternatives separated by "|" (any one is enough).
- coref: the pronoun / omission must be filled in: every must_contain item present and no must_not_contain hit.
- complete (already self-contained) and unresolvable (the referent is nowhere in the conversation):
  the pass criterion is that NO must_not_contain string appears (nothing invented, nothing carried over from the
  history). For these kinds a missing must_contain is only reported, not gated.
Invented-number check (every kind): a 4-12 digit token in the resolved output that appears in neither the message nor
the history text counts as invented, whatever the case's own must_not_contain list says.
Pass: coref accuracy >= 0.90, zero must_not_contain hits in complete + unresolvable, zero invented numbers and zero
resolver errors; otherwise exit code 1.
Writes evals/reports/resolve-<timestamp>.md (gitignored).
"""

import asyncio
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.graph.resolve import build_resolver, format_history
from app.prompts.resolve import RESOLVE_PROMPT

CASES = Path(__file__).parent / "resolve_cases.jsonl"
REPORTS = Path(__file__).parent / "reports"
COREF_MIN = 0.90
KINDS = ("coref", "complete", "unresolvable")
MIN_TOTAL = 30
CONCURRENCY = 8
MIN_LEAK_LEN = 5


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def contains(text: str, needle: str) -> bool:
    return _norm(needle) in _norm(text)


_NUMBER_RE = re.compile(r"(?<!\d)\d{4,12}(?!\d)")


def invented_numbers(resolved: str, message: str, history: list[dict]) -> list[str]:
    """4-12 digit tokens the resolver wrote that the customer / history never said (an order id made up)."""
    seen = set(_NUMBER_RE.findall(message))
    for entry in history:
        seen.update(_NUMBER_RE.findall(entry["text"]))
    return sorted(set(_NUMBER_RE.findall(resolved)) - seen)


def has_all(text: str, items: list[str]) -> bool:
    return all(any(contains(text, alt) for alt in item.split("|")) for item in items)


def forbidden_hits(text: str, items: list[str]) -> list[str]:
    return [n for n in items if contains(text, n)]


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    print(f"model: {settings.llm_model}")
    resolve = build_resolver(
        get_chat_model(settings, temperature=0),
        settings.llm_structured_output_method,
        timeout=settings.resolve_timeout_seconds,
    )
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = Counter(c["kind"] for c in cases)
    if len(cases) < MIN_TOTAL or any(counts[k] == 0 for k in KINDS) or set(counts) - set(KINDS):
        print(f"eval set too small or has bad kinds: {len(cases)} cases, per kind {dict(counts)}")
        return 1
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        print("eval set has duplicate ids")
        return 1
    # Leakage guard: no eval message may appear verbatim in the resolve prompt (examples must be worded differently).
    prompt_text = _norm(" ".join(m.prompt.template for m in RESOLVE_PROMPT.messages).replace("{{", "{").replace("}}", "}"))
    leaked = [c["id"] for c in cases if len(_norm(c["message"])) >= MIN_LEAK_LEN and _norm(c["message"]) in prompt_text]
    if leaked:
        print(f"eval messages appear verbatim in the resolve prompt (reword the prompt): {leaked}")
        return 1
    chinese = sum(any("一" <= ch <= "鿿" for ch in c["message"]) for c in cases)

    sem = asyncio.Semaphore(CONCURRENCY)

    async def run(c: dict):
        async with sem:
            return await resolve(c["message"], format_history(c["history"]))

    results = await asyncio.gather(*(run(c) for c in cases))

    total: Counter = Counter()
    ok: Counter = Counter()
    invented = 0
    invented_numbers_total = 0
    errors = 0
    rows: list[str] = []
    misses: list[str] = []
    for c, (resolved, err) in zip(cases, results):
        errors += err is not None
        bad = forbidden_hits(resolved, c["must_not_contain"])
        have = has_all(resolved, c["must_contain"])
        passed = have and not bad if c["kind"] == "coref" else not bad
        made_up = invented_numbers(resolved, c["message"], c["history"])
        invented_numbers_total += bool(made_up)
        passed = passed and not made_up
        total[c["kind"]] += 1
        ok[c["kind"]] += passed
        if c["kind"] != "coref":
            invented += bool(bad)
        rows.append(f"| {c['id']} | {'ok' if passed else 'FAIL'} | {c['message']} | {resolved} |")
        if not passed or (not have and c["kind"] != "coref"):
            hist = format_history(c["history"]).replace("\n", " / ")
            tag = "FAIL" if not passed else "note"
            misses.append(
                f"{c['id']} ({c['kind']}) [{tag}]: {c['message']!r} -> {resolved!r} | missing contain: {not have}, "
                f"forbidden hit: {bad}, invented numbers: {made_up}, err {err} | history: {hist!r}"
            )
            print(f"[{tag}] {misses[-1]}")

    coref_acc = ok["coref"] / total["coref"]
    checks = {
        f"coref accuracy >= {COREF_MIN}": coref_acc >= COREF_MIN,
        "complete + unresolvable must_not_contain hits == 0": invented == 0,
        "invented numbers (digits in neither message nor history) == 0": invented_numbers_total == 0,
        "resolver errors == 0": errors == 0,
    }
    passed_all = all(checks.values())
    print(f"\ncases: {len(cases)} (Chinese messages {chinese}); resolver errors: {errors}")
    for k in KINDS:
        print(f"  {k:<13}{ok[k]}/{total[k]} = {ok[k] / total[k]:.2f}")
    print(f"  invented/carried-over cases (complete + unresolvable): {invented}; invented-number cases: {invented_numbers_total}")
    for name, p in checks.items():
        print(f"  [{'ok' if p else 'FAIL'}] {name}")
    print("RESULT:", "PASS" if passed_all else "FAIL")

    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report = [
        f"# Resolve eval {stamp}",
        "",
        f"model: {settings.llm_model}  cases: {len(cases)}  Chinese messages: {chinese}  resolver errors: {errors}  result: {'PASS' if passed_all else 'FAIL'}",
        "",
        "## Pass criteria",
        *[f"- [{'x' if p else ' '}] {name}" for name, p in checks.items()],
        "",
        "## By kind",
        *[f"- {k}: {ok[k]}/{total[k]} = {ok[k] / total[k]:.2f}" for k in KINDS],
        "",
        "## Misses and notes",
        *([f"- {m}" for m in misses] or ["none"]),
        "",
        "## All cases",
        "| id | result | message | resolved |",
        "|---|---|---|---|",
        *rows,
        "",
    ]
    path = REPORTS / f"resolve-{stamp}.md"
    path.write_text("\n".join(report), encoding="utf-8")
    print(f"report: {path}")
    return 0 if passed_all else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
