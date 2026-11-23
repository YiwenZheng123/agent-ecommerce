"""Flywheel prompt eval: normalize + dedup + suggested answer against labelled cases (real model).

Per case (evals/flywheel_cases.jsonl):
- dedup: matched_question_id == expect_match (None means no candidate may match);
- rewrite rules: normalized question ends with "?" and contains every `must_keep` keyword
  (case-insensitive, "a|b" means either); judge: does it keep the customer's meaning (yes/no);
- fabrication: suggested_answer contains a number that appears in neither the raw message nor any candidate.
Pass bars: dedup accuracy >= 90%, meaning preserved >= 90% (rules and judge both), fabrications == 0.
Writes evals/reports/flywheel-<timestamp>.md (gitignored).
"""

import asyncio
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.llm import get_chat_model
from app.flywheel.candidates import Candidate
from app.flywheel.normalizer import NormalizeError, NormalizeResult, build_normalizer

CASES = Path(__file__).parent / "flywheel_cases.jsonl"
REPORTS = Path(__file__).parent / "reports"
DEDUP_MIN = 0.90
MEANING_MIN = 0.90
CONCURRENCY = 4

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_NUMBER_WORDS = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|forty|fifty|sixty|ninety|hundred)\b",
    re.IGNORECASE,
)


def judge_model_name(settings: Settings) -> str:
    return settings.judge_model or settings.llm_model  # "" counts as unset too


def _numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(text)) | {w.lower() for w in _NUMBER_WORDS.findall(text)}


def fabricated_numbers(answer: str, raw: str, candidate_questions: list[str]) -> list[str]:
    """Numbers in the suggested answer that neither the customer's message nor any candidate mentions."""
    allowed = _numbers(raw).union(*(_numbers(q) for q in candidate_questions))
    return sorted(_numbers(answer) - allowed)


def _has(low: str, needle: str) -> bool:
    return any(alt.strip().lower() in low for alt in needle.split("|"))


def rule_problems(case: dict, normalized: str) -> list[str]:
    low = normalized.lower()
    problems = []
    if not normalized.rstrip().endswith("?"):
        problems.append("does not end with '?'")
    problems += [f"missing {k!r}" for k in case["must_keep"] if not _has(low, k)]
    return problems


class MeaningVerdict(BaseModel):
    preserved: bool
    reason: str


_JUDGE_PROMPT = (
    "A customer wrote a message to a store. It was rewritten as a standard FAQ question.\n"
    "Does the FAQ question keep the customer's original meaning and every concrete subject (product, country, "
    "policy, condition) they asked about, without adding or dropping anything important? If the message has several "
    "questions, all of them must be covered. Answer preserved=true or false with a one-sentence reason.\n\n"
    "Customer message: {raw}\nFAQ question: {normalized}"
)


def build_meaning_judge(settings: Settings):
    judge_settings = settings.model_copy(update={"llm_model": judge_model_name(settings)})
    model = get_chat_model(judge_settings, temperature=0).with_structured_output(
        MeaningVerdict, method=settings.llm_structured_output_method
    )

    async def judge(raw: str, normalized: str) -> MeaningVerdict:
        result = await model.ainvoke(_JUDGE_PROMPT.format(raw=raw, normalized=normalized))
        return result if isinstance(result, MeaningVerdict) else MeaningVerdict.model_validate(result)

    return judge


async def run_case(case: dict, normalize, judge, sem: asyncio.Semaphore) -> dict:
    cands = [Candidate(c["id"], c["question"], c["status"]) for c in case["candidates"]]
    async with sem:
        try:
            res: NormalizeResult = await normalize(case["raw"], cands)
        except NormalizeError as exc:
            return {"case": case, "error": str(exc)}
        verdict = await judge(case["raw"], res.normalized_question)
    fab = fabricated_numbers(res.suggested_answer, case["raw"], [c["question"] for c in case["candidates"]])
    return {
        "case": case,
        "result": res,
        "dedup_ok": res.matched_question_id == case["expect_match"],
        "rule_problems": rule_problems(case, res.normalized_question),
        "judge": verdict,
        "fabricated": fab,
    }


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    n = len(rows)
    dedup = sum(r["dedup_ok"] for r in ok)
    meaning = sum(1 for r in ok if not r["rule_problems"] and r["judge"].preserved)
    fabs = sum(1 for r in ok if r["fabricated"])
    return {
        "n": n,
        "errors": n - len(ok),
        "dedup_rate": dedup / n,
        "meaning_rate": meaning / n,
        "fabrications": fabs,
        "passed": n == len(ok) and dedup / n >= DEDUP_MIN and meaning / n >= MEANING_MIN and fabs == 0,
    }


def render_report(rows: list[dict], s: dict, meta: dict) -> str:
    lines = [
        f"# Flywheel prompt eval {meta['stamp']}",
        "",
        f"model: {meta['model']}  judge: {meta['judge']}  method: {meta['method']}",
        "",
        f"- dedup accuracy: {s['dedup_rate']:.2%} (>= {DEDUP_MIN:.0%})",
        f"- meaning preserved (rules + judge): {s['meaning_rate']:.2%} (>= {MEANING_MIN:.0%})",
        f"- fabricated-number answers: {s['fabrications']} (must be 0)",
        f"- call errors: {s['errors']}",
        f"- RESULT: {'PASS' if s['passed'] else 'FAIL'}",
        "",
        "## Cases",
    ]
    for r in rows:
        c = r["case"]
        if "error" in r:
            lines += [f"- [ERROR] {c['id']}: {r['error']}"]
            continue
        res = r["result"]
        bad = []
        if not r["dedup_ok"]:
            bad.append(f"dedup got {res.matched_question_id} expected {c['expect_match']}")
        bad += r["rule_problems"]
        if not r["judge"].preserved:
            bad.append(f"judge: {r['judge'].reason}")
        if r["fabricated"]:
            bad.append(f"fabricated numbers {r['fabricated']}")
        lines += [
            f"- [{'FAIL' if bad else 'ok'}] {c['id']} ({c['note']})",
            f"  - raw: {c['raw']}",
            f"  - normalized: {res.normalized_question}",
            f"  - suggested: {res.suggested_answer}",
            f"  - matched: {res.matched_question_id} (expected {c['expect_match']})",
        ]
        lines += [f"  - PROBLEM: {b}" for b in bad]
    return "\n".join(lines) + "\n"


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    normalize = build_normalizer(
        get_chat_model(settings, temperature=0),
        settings.llm_structured_output_method,
        timeout=settings.flywheel_timeout_seconds,
    )
    judge = build_meaning_judge(settings)
    cases = [json.loads(x) for x in CASES.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    sem = asyncio.Semaphore(CONCURRENCY)
    rows = await asyncio.gather(*(run_case(c, normalize, judge, sem) for c in cases))
    s = summarize(rows)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    meta = {
        "stamp": stamp,
        "model": settings.llm_model,
        "judge": judge_model_name(settings),
        "method": settings.llm_structured_output_method,
    }
    report = render_report(rows, s, meta)
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"flywheel-{stamp}.md"
    path.write_text(report, encoding="utf-8")
    print(report)
    print(f"report: {path}")
    return 0 if s["passed"] else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
