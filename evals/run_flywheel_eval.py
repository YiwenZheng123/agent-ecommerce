"""Flywheel prompt eval: normalize + dedup + suggested answer against labelled cases (real model).

Per case (evals/flywheel_cases.jsonl):
- dedup: matched_question_id == expect_match (None means no candidate may match);
- rewrite rules: normalized question ends with "?" and contains every `must_keep` keyword
  (case-insensitive, "a|b" means either); judge: does it keep the customer's meaning (yes/no);
- fabrication: suggested_answer contains a number that appears in neither the raw message nor any candidate.
Rule checks also: no identifiers (has_identifier), exactly one question (is_single_question).
Pass bars: dedup accuracy >= 90% both over all cases and over candidate-bearing cases only, meaning preserved >= 90% (rules and judge both), fabrications == 0.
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

_DIGITS = re.compile(r"\d[\d,]*(?:\.\d+)?")
_UNITS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000, "million": 1000000,
}
_TENS = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
_ONES = "one|two|three|four|five|six|seven|eight|nine"
_COMPOUND = re.compile(rf"\b({_TENS})[-\s]({_ONES})\b", re.IGNORECASE)
_WORDS = re.compile(r"\b(?:" + "|".join(_UNITS) + r")\b", re.IGNORECASE)
# Durations / vague quantities that state a time frame without a digit ("within a week", "a couple of days").
_DURATION = re.compile(r"\b(week|fortnight|month|year)s?\b|\b(weekly|monthly|yearly|annual(?:ly)?)\b", re.IGNORECASE)
_VAGUE = re.compile(r"\b(?:a couple of|a few|several)\s+\w+", re.IGNORECASE)
_CN_DURATION = re.compile(r"周|星期|个月|年")
_CN_NUM = re.compile(r"[零一二两三四五六七八九十百千万]+")
_CN_DIGIT = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_MULT = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_CN_DURATION_NAME = {"周": "week", "星期": "week", "个月": "month", "年": "year"}
_EN_DURATION_NAME = {"weekly": "week", "monthly": "month", "yearly": "year", "annual": "year", "annually": "year"}


def _cn_value(text: str) -> int:
    total, current = 0, 0
    for ch in text:
        if ch in _CN_DIGIT:
            current = _CN_DIGIT[ch]
        elif ch == "万":
            total = (total + current) * 10000
            current = 0
        else:
            total += (current or 1) * _CN_MULT[ch]
            current = 0
    return total + current


def _numbers(text: str) -> set[str]:
    """Digits, English number words, Chinese numerals (all as plain integers) and unnumbered durations."""
    found: set[str] = set()
    for m in _DIGITS.finditer(text):
        value = m.group().replace(",", "").rstrip(".")
        found.add(str(int(float(value))) if float(value).is_integer() else value)
    for m in _COMPOUND.finditer(text):
        found.add(str(_UNITS[m.group(1).lower()] + _UNITS[m.group(2).lower()]))
    text_wo_compound = _COMPOUND.sub(" ", text)
    found |= {str(_UNITS[w.lower()]) for w in _WORDS.findall(text_wo_compound)}
    for m in _CN_NUM.finditer(text):
        # a bare 一 is usually "a / one of" (一下, 一个), so it only counts before a duration or magnitude
        if m.group() == "一" and not re.match(r"个?(周|天|年|月|星期)", text[m.end():]):
            continue
        found.add(str(_cn_value(m.group())))
    for m in _DURATION.finditer(text):
        name = (m.group(1) or _EN_DURATION_NAME[m.group(2).lower()]).lower()
        found.add(f"unit:{name}")
    found |= {f"unit:{_CN_DURATION_NAME[m.group()]}" for m in _CN_DURATION.finditer(text)}
    found |= {f"vague:{m.group().lower()}" for m in _VAGUE.finditer(text)}
    return found


def fabricated_numbers(answer: str, raw: str, candidate_questions: list[str]) -> list[str]:
    """Numbers / durations in the suggested answer that neither the customer's message nor any candidate mentions."""
    allowed = _numbers(raw).union(*(_numbers(q) for q in candidate_questions))
    return sorted(_numbers(answer) - allowed)


def judge_model_name(settings: Settings) -> str:
    return settings.judge_model or settings.llm_model  # "" counts as unset too


def _has(low: str, needle: str) -> bool:
    return any(alt.strip().lower() in low for alt in needle.split("|"))


_IDENTIFIER = re.compile(
    r"\b(?:order|parcel|package|shipment|tracking|ticket)s?\s*(?:no\.?|number|num|id)?\s*#?\s*(?=[A-Za-z0-9-]*\d{3,})[A-Za-z0-9-]{4,}"  # id after a keyword
    r"|[\w.+-]+@[\w-]+\.[\w.-]+"  # email
    r"|#\d+"
    r"|(?<![A-Za-z\d$.,])\d{7,}(?![A-Za-z\d%])"  # long bare digit run (phone / tracking number)
    r"|\b\d{3}[-. ]\d{3}[-. ]\d{4}\b",  # phone 555-867-5309
    re.IGNORECASE,
)
_INTERROGATIVE = r"(?:what|how|when|where|why|who|which|can|could|do|does|did|is|are|will|would|should|may)"
_JOINED_QUESTIONS = re.compile(rf"\s(?:and|or)\s+{_INTERROGATIVE}\b", re.IGNORECASE)


def has_identifier(question: str) -> bool:
    """Ids after order/parcel/tracking/ticket keywords, emails, #123, phone numbers, long digit runs. Product model numbers and amounts are allowed."""
    return bool(_IDENTIFIER.search(question))


def is_single_question(question: str) -> bool:
    """Exactly one trailing '?' and no second interrogative clause joined by 'and' / 'or'."""
    q = question.strip()
    return q.count("?") == 1 and q.endswith("?") and not _JOINED_QUESTIONS.search(q)


def rule_problems(case: dict, normalized: str) -> list[str]:
    low = normalized.lower()
    problems = []
    if not normalized.rstrip().endswith("?"):
        problems.append("does not end with '?'")
    elif not is_single_question(normalized):
        problems.append("not a single question")
    if has_identifier(normalized):
        problems.append("contains an identifier")
    problems += [f"missing {k!r}" for k in case["must_keep"] if not _has(low, k)]
    return problems


class MeaningVerdict(BaseModel):
    preserved: bool
    reason: str


_JUDGE_PROMPT = (
    "A customer wrote a message to a store. It was rewritten as a standard FAQ question.\n"
    "Does the FAQ question keep the customer's original meaning and every concrete subject (product, country, "
    "policy, condition) they asked about, without adding or dropping anything important? Order numbers, names and "
    "other personal identifiers should be dropped and an order-status request may become the general form "
    "('How can I track my order?'); if the message has several questions, the FAQ question only needs to cover one "
    "general knowledge question from it, which must be something the customer really asked. Answer preserved=true or false with a one-sentence reason.\n\n"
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
        try:
            verdict = await judge(case["raw"], res.normalized_question)
        except Exception as exc:  # one bad judge call must not abort the run; it blocks PASS instead
            verdict = None
            judge_error = type(exc).__name__
        else:
            judge_error = None
    fab = fabricated_numbers(res.suggested_answer, case["raw"], [c["question"] for c in case["candidates"]])
    return {
        "case": case,
        "result": res,
        "dedup_ok": res.matched_question_id == case["expect_match"],
        "rule_problems": rule_problems(case, res.normalized_question),
        "judge": verdict,
        "judge_error": judge_error,
        "fabricated": fab,
    }


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    n = len(rows)
    dedup = sum(r["dedup_ok"] for r in ok)
    meaning = sum(1 for r in ok if not r["rule_problems"] and r["judge"] is not None and r["judge"].preserved)
    judge_errors = sum(1 for r in ok if r["judge"] is None)
    with_cands = [r for r in ok if r["case"]["candidates"]]
    n_cands = sum(1 for r in rows if r["case"]["candidates"])
    cand_dedup = sum(r["dedup_ok"] for r in with_cands)
    fabs = sum(1 for r in ok if r["fabricated"])
    return {
        "n": n,
        "errors": n - len(ok),
        "judge_errors": judge_errors,
        "dedup_rate": dedup / n,
        "cand_n": n_cands,
        "cand_dedup_rate": cand_dedup / n_cands if n_cands else 1.0,
        "meaning_rate": meaning / n,
        "fabrications": fabs,
        "passed": (
            n == len(ok)
            and judge_errors == 0
            and dedup / n >= DEDUP_MIN
            and (cand_dedup / n_cands if n_cands else 1.0) >= DEDUP_MIN
            and meaning / n >= MEANING_MIN
            and fabs == 0
        ),
    }


def render_report(rows: list[dict], s: dict, meta: dict) -> str:
    lines = [
        f"# Flywheel prompt eval {meta['stamp']}",
        "",
        f"model: {meta['model']}  judge: {meta['judge']}  method: {meta['method']}",
        "",
        f"- dedup accuracy, all cases: {s['dedup_rate']:.2%} (>= {DEDUP_MIN:.0%})",
        f"- dedup accuracy, candidate-bearing cases only ({s['cand_n']}): {s['cand_dedup_rate']:.2%} (>= {DEDUP_MIN:.0%})",
        f"- meaning preserved (rules + judge): {s['meaning_rate']:.2%} (>= {MEANING_MIN:.0%})",
        f"- fabricated-number answers: {s['fabrications']} (must be 0)",
        f"- call errors: {s['errors']}  judge errors: {s['judge_errors']} (both must be 0)",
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
        if r["judge"] is None:
            bad.append(f"judge error: {r['judge_error']}")
        elif not r["judge"].preserved:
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
