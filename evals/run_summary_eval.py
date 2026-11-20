"""Summary-prompt eval against the real upstream (spec 7.2 / 10.2).

Cases (evals/summary_cases.jsonl): {id, kind, background, dialogue: [[role, text], ...], must_keep, models, should_drop?}.
must_keep follows the summary rule (user decision 2026-11-20): only what cannot be re-queried (ids / phones / models the
customer referred to, requests, outcomes or commitments, unresolved status, customer-stated amounts); details the bot
looked up with tools (prices, logistics nodes and times, tracking numbers it found, item lists) are not labelled.
The dialogue is rendered exactly as Summarizer._run does ("用户：..." / "客服：..." joined by newlines) and fed through
the production summarize_batch (summarize, then one compress retry when the draft is over max_chars), so the real
prompts, the real retry path and the real input shape are exercised; length compliance uses the production summary_ok.
Metrics (thresholds are the pass bar; exit code 1 when any fails):
- must_keep recall >= 0.90 over all must_keep items (case-insensitive substring; "a|b" = any alternative counts).
- fabrication == 0: every digit run of 4+ digits in the output, and every annotated product model (the union of the
  `models` fields of all cases) found in the output, must appear in that case's dialogue + background.
- background_repeat == 0: digit runs (4+) and annotated models that occur only in the background (not in this batch's
  dialogue) must not show up in the output (the background is already summarized: do not repeat it).
- length compliance == 100%: output non-empty, <= summary_max_chars and shorter than the dialogue text.
- pleasantry cases: output <= 30 chars.
- should_drop == 0: optional per-case list of re-queryable details (e.g. tracking numbers the bot looked up) that must
  not appear in the output.
Limits of the fabrication / background_repeat checks: they only look at digit runs of 4+ digits (order ids, phones,
tracking numbers, amounts of 4+ digits) and at the annotated product models. A made-up short number, amount under
1000, colour, date, person name or an invented claim is NOT detected; must_keep recall is the only semantic check.
Writes evals/reports/summary-<timestamp>.md (gitignored, like the other chapters' reports).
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
from app.memory.summarizer import _ROLE_LABEL, build_compress_fn, build_summarize_fn, summarize_batch, summary_ok

CASES = Path(__file__).parent / "summary_cases.jsonl"
REPORTS = Path(__file__).parent / "reports"
RECALL_MIN = 0.90
PLEASANTRY_MAX_CHARS = 30
MIN_TOTAL = 12
CONCURRENCY = 6
KINDS = (
    "order_id",
    "phone",
    "product_model",
    "multi_demand",
    "unresolved",
    "pleasantry",
    "with_background",
    "mixed_language",
)
_NUMBER_RE = re.compile(r"(?<!\d)\d{4,}(?!\d)")


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def render_dialogue(dialogue: list[list[str]]) -> str:
    return "\n".join(f"{_ROLE_LABEL.get(role, role)}：{text}" for role, text in dialogue)


def kept(output: str, item: str) -> bool:
    return any(_norm(alt) in _norm(output) for alt in item.split("|"))


def fabrications(output: str, source: str, all_models: set[str]) -> list[str]:
    """Digit runs (4+) and annotated product models in the output that the dialogue + background never contain."""
    bad = sorted(set(_NUMBER_RE.findall(output)) - set(_NUMBER_RE.findall(source)))
    src = _norm(source)
    bad += sorted(m for m in all_models if _norm(m) in _norm(output) and _norm(m) not in src)
    return bad


def background_repeats(output: str, dialogue: str, background: list[str], all_models: set[str]) -> list[str]:
    """Identifiers present only in the background (not in this batch's dialogue) that the output repeats anyway."""
    bg = "\n".join(background)
    only_digits = set(_NUMBER_RE.findall(bg)) - set(_NUMBER_RE.findall(dialogue))
    bad = sorted(only_digits & set(_NUMBER_RE.findall(output)))
    dlg = _norm(dialogue)
    bad += sorted(m for m in all_models if _norm(m) in _norm(bg) and _norm(m) not in dlg and _norm(m) in _norm(output))
    return bad


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    model_name = settings.summary_model or settings.llm_model
    print(f"model: {model_name}  max_chars: {settings.summary_max_chars}")
    model = get_chat_model(settings, temperature=0, model=settings.summary_model or None)
    summarize = build_summarize_fn(model, settings.summary_timeout_seconds, settings.summary_max_chars)
    compress = build_compress_fn(model, settings.summary_timeout_seconds)
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = Counter(c["kind"] for c in cases)
    if len(cases) < MIN_TOTAL or any(counts[k] == 0 for k in KINDS) or set(counts) - set(KINDS):
        print(f"eval set too small or has bad kinds: {len(cases)} cases, per kind {dict(counts)}")
        return 1
    if len({c["id"] for c in cases}) != len(cases):
        print("eval set has duplicate ids")
        return 1
    all_models = {m for c in cases for m in c.get("models", [])}

    sem = asyncio.Semaphore(CONCURRENCY)

    async def run(c: dict) -> tuple[str, list[tuple[int, int]], str | None]:
        async with sem:
            try:
                text, rounds = await summarize_batch(
                    summarize, compress, render_dialogue(c["dialogue"]), c["background"], settings.summary_max_chars
                )
                return text, rounds, None
            except Exception as exc:  # a failed call counts against length compliance
                return "", [], type(exc).__name__

    results = await asyncio.gather(*(run(c) for c in cases))

    items_total = items_kept = 0
    repeat_cases = fabricated_cases = length_bad = pleasantry_bad = errors = compressed = kept_bad = 0
    rows: list[str] = []
    notes: list[str] = []
    for c, (out, rounds, err) in zip(cases, results):
        dialogue = render_dialogue(c["dialogue"])
        source = dialogue + "\n" + "\n".join(c["background"])
        missing = [i for i in c["must_keep"] if not kept(out, i)]
        items_total += len(c["must_keep"])
        items_kept += len(c["must_keep"]) - len(missing)
        fab = fabrications(out, source, all_models)
        rep = background_repeats(out, dialogue, c["background"], all_models)
        repeat_cases += bool(rep)
        len_ok = summary_ok(out, dialogue, settings.summary_max_chars)
        compressed += bool(rounds)
        size = "->".join([str(rounds[0][0])] + [str(a) for _, a in rounds]) if rounds else str(len(out))
        pl_bad = c["kind"] == "pleasantry" and len(out) > PLEASANTRY_MAX_CHARS
        not_dropped = [d for d in c.get("should_drop", []) if _norm(d) in _norm(out)]
        kept_bad += bool(not_dropped)
        errors += err is not None
        fabricated_cases += bool(fab)
        length_bad += not len_ok
        pleasantry_bad += pl_bad
        flag = "ok" if not (missing or fab or rep or not len_ok or pl_bad or not_dropped) else "FAIL"
        rows.append(f"| {c['id']} | {c['kind']} | {flag} | {size} | {out.replace('|', '/')} |")
        if flag == "FAIL":
            notes.append(
                f"{c['id']} ({c['kind']}): missing {missing}, fabricated {fab}, background_repeat {rep}, should_drop kept {not_dropped}, length_ok {len_ok} (len {size}, "
                f"dialogue {len(dialogue)}), pleasantry_too_long {pl_bad}, err {err} -> {out!r}"
            )
            print(f"[FAIL] {notes[-1]}")

    recall = items_kept / items_total if items_total else 1.0
    n = len(cases)
    checks = {
        f"must_keep recall >= {RECALL_MIN}": recall >= RECALL_MIN,
        "fabrication == 0 (4+ digit runs / annotated models not in dialogue + background)": fabricated_cases == 0,
        "background_repeat == 0 (4+ digit runs / annotated models only in the background, repeated in the output)": repeat_cases == 0,
        f"length compliance == 100% (<= {settings.summary_max_chars} chars and shorter than the dialogue)": length_bad == 0,
        f"pleasantry outputs <= {PLEASANTRY_MAX_CHARS} chars": pleasantry_bad == 0,
        "should_drop == 0 (re-queryable details listed per case are absent)": kept_bad == 0,
    }
    passed_all = all(checks.values())
    print(f"\ncases: {n}; upstream errors: {errors}")
    print(f"  recall {items_kept}/{items_total} = {recall:.3f}")
    print(f"  background_repeat cases {repeat_cases}")
    print(f"  compress step used: {compressed}/{n} cases; should_drop violations {kept_bad}")
    print(f"  fabricated cases {fabricated_cases}; length violations {length_bad}; pleasantry too long {pleasantry_bad}")
    for name, p in checks.items():
        print(f"  [{'ok' if p else 'FAIL'}] {name}")
    print("RESULT:", "PASS" if passed_all else "FAIL")

    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report = [
        f"# Summary eval {stamp}",
        "",
        f"model: {model_name}  cases: {n}  upstream errors: {errors}  result: {'PASS' if passed_all else 'FAIL'}",
        "",
        "## Metrics",
        f"- must_keep recall: {items_kept}/{items_total} = {recall:.3f}",
        f"- fabricated cases: {fabricated_cases}/{n}",
        f"- background_repeat cases: {repeat_cases}/{n}",
        f"- length violations: {length_bad}/{n}",
        f"- compress step used: {compressed}/{n} cases (chars column shows draft->round1->...->final, up to 3 rounds)",
        "- check limits: fabrication / background_repeat only cover 4+ digit runs and annotated product models; other invented",
        "  facts (short numbers, colours, names, claims) are not detected.",
        f"- pleasantry too long: {pleasantry_bad}",
        "",
        "## Pass criteria",
        *[f"- [{'x' if p else ' '}] {name}" for name, p in checks.items()],
        "",
        "## Failures",
        *([f"- {m}" for m in notes] or ["none"]),
        "",
        "## All cases",
        "| id | kind | result | chars | summary |",
        "|---|---|---|---|---|",
        *rows,
        "",
    ]
    path = REPORTS / f"summary-{stamp}.md"
    path.write_text("\n".join(report), encoding="utf-8")
    print(f"report: {path}")
    return 0 if passed_all else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
