"""Multi-turn dialogue eval against the real upstream (spec 12.2, acceptance criterion 1).

Cases (evals/dialogue_cases.jsonl): {id, turns: [{user, assistant, expect_intent, must_contain}]}.
Each turn is run independently with the annotated earlier turns (user + assistant text) as history, windowed with
the production `history_window` (RESOLVE_HISTORY_TURNS), then resolver -> classifier exactly as the graph does
(the classifier gets the resolved message and the formatted window; the production INTENT_MIN_CONFIDENCE gate
applies). The Agent is not called.
A turn passes when the gated intent equals `expect_intent`, the resolved message contains every `must_contain`
item (case-insensitive substring; "a|b" means either) and contains no invented number (a 4-12 digit token in neither
the message nor the window). Pass: every turn of every dialogue (100%) and zero resolver errors; otherwise exit 1.
Writes evals/reports/dialogue-<timestamp>.md (gitignored).
"""

import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.graph.intent import build_classifier
from app.graph.resolve import build_resolver, format_history, history_window
from app.graph.state import INTENTS, OTHER
from app.prompts.intent import INTENT_PROMPT
from app.prompts.resolve import RESOLVE_PROMPT
from evals.run_resolve_eval import has_all, invented_numbers

CASES = Path(__file__).parent / "dialogue_cases.jsonl"
REPORTS = Path(__file__).parent / "reports"
MIN_DIALOGUES = 3
MIN_TURNS = 5
CONCURRENCY = 8
MIN_LEAK_LEN = 5


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _prompt_text(prompt) -> str:
    return _norm(" ".join(m.prompt.template for m in prompt.messages).replace("{{", "{").replace("}}", "}"))


def _other_eval_messages() -> set[str]:
    """User messages of the intent / resolve eval sets: the dialogues must be written fresh."""
    out: set[str] = set()
    for name in ("intent_cases.jsonl", "resolve_cases.jsonl"):
        for line in (Path(__file__).parent / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.add(_norm(json.loads(line)["message"]))
    return out


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    print(f"model: {settings.llm_model}")
    resolve = build_resolver(
        get_chat_model(settings, temperature=0),
        settings.llm_structured_output_method,
        timeout=settings.resolve_timeout_seconds,
    )
    classify = build_classifier(
        get_chat_model(settings, temperature=0),
        settings.llm_structured_output_method,
        timeout=settings.intent_timeout_seconds,
        min_confidence=settings.intent_min_confidence,
    )
    dialogues = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(dialogues) < MIN_DIALOGUES or any(len(d["turns"]) < MIN_TURNS for d in dialogues):
        print(f"need >= {MIN_DIALOGUES} dialogues of >= {MIN_TURNS} turns each")
        return 1
    bad = [t["expect_intent"] for d in dialogues for t in d["turns"] if t["expect_intent"] not in INTENTS]
    if bad:
        print(f"bad intent labels: {bad}")
        return 1
    # Leakage guard: no user message may appear verbatim in either prompt or in the other eval sets.
    prompts = _prompt_text(RESOLVE_PROMPT) + " " + _prompt_text(INTENT_PROMPT)
    others = _other_eval_messages()
    leaked = [
        f"{d['id']}#{n}"
        for d in dialogues
        for n, t in enumerate(d["turns"], 1)
        if len(_norm(t["user"])) >= MIN_LEAK_LEN and (_norm(t["user"]) in prompts or _norm(t["user"]) in others)
    ]
    if leaked:
        print(f"dialogue user messages appear verbatim in a prompt or another eval set (reword): {leaked}")
        return 1

    sem = asyncio.Semaphore(CONCURRENCY)

    async def run_turn(d: dict, n: int):
        turn = d["turns"][n]
        earlier = []
        for prev in d["turns"][:n]:
            earlier += [HumanMessage(prev["user"]), AIMessage(prev["assistant"])]
        window = history_window(earlier, settings.resolve_history_turns)
        async with sem:
            resolved, err = await resolve(turn["user"], format_history(window))
            decision = await classify(resolved, format_history(window))
        return resolved, err, decision

    jobs = [(d, n) for d in dialogues for n in range(len(d["turns"]))]
    results = await asyncio.gather(*(run_turn(d, n) for d, n in jobs))

    turns_ok = 0
    errors = 0
    rows: list[str] = []
    misses: list[str] = []
    per_dialogue: dict[str, list[int]] = {d["id"]: [0, 0] for d in dialogues}
    for (d, n), (resolved, err, decision) in zip(jobs, results):
        t = d["turns"][n]
        got = decision.intent if decision.error is None else OTHER
        intent_ok = got == t["expect_intent"]
        contain_ok = has_all(resolved, t["must_contain"])
        errors += err is not None
        earlier = []
        for prev in d["turns"][:n]:
            earlier += [HumanMessage(prev["user"]), AIMessage(prev["assistant"])]
        made_up = invented_numbers(resolved, t["user"], history_window(earlier, settings.resolve_history_turns))
        ok = intent_ok and contain_ok and not made_up
        turns_ok += ok
        per_dialogue[d["id"]][0] += ok
        per_dialogue[d["id"]][1] += 1
        rows.append(
            f"| {d['id']}#{n + 1} | {'ok' if ok else 'FAIL'} | {t['user']} | {resolved} | {t['expect_intent']} | {got} ({decision.confidence:.2f}) |"
        )
        if not ok:
            misses.append(
                f"{d['id']}#{n + 1}: {t['user']!r} -> resolved {resolved!r} (err {err}); expected {t['expect_intent']}, "
                f"got {got} (raw {decision.intent}, conf {decision.confidence:.2f}, err {decision.error}); "
                f"contain ok: {contain_ok} (need {t['must_contain']}); invented numbers: {made_up}"
            )
            print(f"[FAIL] {misses[-1]}")

    total = len(jobs)
    passed = turns_ok == total and errors == 0
    print(f"resolver errors: {errors}")
    print(f"\ndialogues: {len(dialogues)}, turns: {total}; correct turns (intent + resolution): {turns_ok}/{total} = {turns_ok / total:.3f}")
    for did, (o, n) in per_dialogue.items():
        print(f"  {did:<32}{o}/{n}")
    print("RESULT:", "PASS" if passed else "FAIL")

    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report = [
        f"# Dialogue eval {stamp}",
        "",
        f"model: {settings.llm_model}  gate: {settings.intent_min_confidence}  dialogues: {len(dialogues)}  turns: {total}",
        f"correct turns: {turns_ok}/{total} = {turns_ok / total:.3f}; result: {'PASS' if passed else 'FAIL'} (target 100%)",
        "",
        "## Per dialogue",
        *[f"- {did}: {o}/{n}" for did, (o, n) in per_dialogue.items()],
        "",
        "## Misses",
        *([f"- {m}" for m in misses] or ["none"]),
        "",
        "## All turns",
        "| turn | result | user | resolved | expected | got (conf) |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
    ]
    path = REPORTS / f"dialogue-{stamp}.md"
    path.write_text("\n".join(report), encoding="utf-8")
    print(f"report: {path}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
