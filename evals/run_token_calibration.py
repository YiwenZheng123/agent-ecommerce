"""Token divisor calibration against the real upstream (ch07 spec 5.4 / 10.2).

    uv run python -m evals.run_token_calibration [--divisor D]

Every probe is one real chat call with the output capped at 1 token (`extra_body.max_tokens`, as the agent sends
it); only `usage_metadata["input_tokens"]` is used. Content comes from the repo's own material:
- Chinese user text: Chinese messages of intent_cases / resolve_cases and the user lines of summary_cases;
- English user text: dialogue_cases and the English intent_cases messages;
- English replies: dialogue_cases assistant lines and resolve_cases history replies;
- tool JSON: real query_order / query_logistics / query_product results from the production registry (mock data);
- evidence: knowledge_chunks rows (MySQL) rendered exactly as app.prompts.agent.evidence_text renders them.

1. Per-type ratios: one user message holding a whole pool, minus a one-character probe (the chat-template overhead).
2. Fit: 24 multi-turn contexts in the agent's real shape (layer-1 style turns with tool calls, the current message
   and a materials message). x = the characters count_tokens_approximately counts, y = input_tokens minus the
   estimator's own 3 tokens per message; least squares through the origin gives chars_per_token = sum(x^2)/sum(xy).
   The estimator is then re-run per context at the fitted and at the provisional divisor (signed error; negative =
   under-estimate, which is the dangerous direction for the budget).
3. Estimate check: SYSTEM_PROMPT_TOKENS_EST against the real system prompt + bound tool schemas (agent set, refund
   set, and the full registry the startup self-check measures), and EVIDENCE_TOKENS_PER_ITEM against real evidence
   lines; drift over 20% is flagged.
4. Two agent-path calls with the real output cap, to record output_tokens.

Writes evals/reports/tokens-<timestamp>.md (gitignored). Exit code is 0 unless an upstream call keeps failing.
"""

import argparse
import asyncio
import json
import math
import random
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.utils.function_calling import convert_to_openai_tool
from sqlalchemy import text

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.db.engine import create_engine_from_url
from app.graph.agent import AGENT_TOOL_NAMES, offer_human_options, output_cap_kwargs, record_refund_verdict
from app.prompts.agent import build_agent_prompt, evidence_text, materials_message
from app.tools import build_registry
from app.tools.registry import ToolContext

EVALS = Path(__file__).parent
REPORTS = EVALS / "reports"
DRIFT_TOLERANCE = 0.20
N_CONTEXTS = 24
EXTRA_PER_MESSAGE = 3  # count_tokens_approximately's default extra_tokens_per_message
CONCURRENCY = 4
SEED = 7
_CJK = re.compile(r"[一-鿿]")


def _jsonl(name: str) -> list[dict]:
    return [json.loads(line) for line in (EVALS / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def _has_cjk(s: str) -> bool:
    return bool(_CJK.search(s))


def load_text_pools() -> dict[str, list[str]]:
    intent, resolve, dialogue, summary = (
        _jsonl("intent_cases.jsonl"),
        _jsonl("resolve_cases.jsonl"),
        _jsonl("dialogue_cases.jsonl"),
        _jsonl("summary_cases.jsonl"),
    )
    zh_user = [c["message"] for c in intent + resolve if _has_cjk(c["message"])]
    zh_user += [t for c in summary for role, t in c["dialogue"] if role == "user" and _has_cjk(t)]
    en_user = [t["user"] for c in dialogue for t in c["turns"]]
    en_user += [c["message"] for c in intent if not _has_cjk(c["message"])]
    en_reply = [t["assistant"] for c in dialogue for t in c["turns"]]
    en_reply += [h["text"] for c in resolve for h in c["history"] if h["role"] == "assistant" and not _has_cjk(h["text"])]
    dedupe = lambda xs: list(dict.fromkeys(x.strip() for x in xs if x.strip()))  # noqa: E731
    return {"zh_user": dedupe(zh_user), "en_user": dedupe(en_user), "en_reply": dedupe(en_reply)}


async def load_tool_results(settings) -> list[tuple[str, dict, str]]:
    """(tool name, args, ToolMessage content) from the production registry on the deterministic mock data."""
    registry = build_registry(settings)
    context = ToolContext(conversation_id=0, session_factory=None, max_results=settings.tool_max_results, user_id="calibration")
    calls: list[tuple[str, dict]] = []
    calls += [("query_order", {"order_id": str(i)}) for i in range(1001, 1011)]
    calls += [("query_logistics", {"order_id": str(i)}) for i in range(1001, 1011)]
    calls += [("query_product", {"keyword": k}) for k in ("earbuds", "watch", "mat", "lamp", "jacket", "book")]
    calls += [("query_product", {"category": c}) for c in ("electronics", "home", "sports")]
    out = []
    for i, (name, args) in enumerate(calls):
        result = await registry.execute({"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}, context)
        out.append((name, args, result.content))
    return out


async def load_evidence(settings) -> list[dict]:
    engine = create_engine_from_url(settings.database_url)
    try:
        async with engine.connect() as conn:
            rows = (await conn.execute(text("SELECT questions, answer FROM knowledge_chunks ORDER BY id"))).all()
    finally:
        await engine.dispose()
    return [{"n": 0, "question": q.split("\n", 1)[0], "answer": a} for q, a in rows]


def numbered(items: list[dict]) -> list[dict]:
    return [{**c, "n": n} for n, c in enumerate(items, start=1)]


def estimator_chars(messages: list[BaseMessage]) -> int:
    """The characters count_tokens_approximately divides (content + role + tool-call repr + tool_call_id)."""
    total = 0
    for m in messages:
        total += len(m.content) if isinstance(m.content, str) else len(repr(m.content))
        if isinstance(m, AIMessage) and m.tool_calls:
            total += len(repr(m.tool_calls))
        if isinstance(m, ToolMessage):
            total += len(m.tool_call_id)
        total += len({"human": "user", "ai": "assistant", "tool": "tool", "system": "system"}[m.type])
    return total


class Probe:
    def __init__(self, settings):
        self.model = get_chat_model(settings, temperature=0)
        self.cap1 = output_cap_kwargs(self.model, 1)
        self.sem = asyncio.Semaphore(CONCURRENCY)
        self.calls = 0

    async def input_tokens(self, messages: list[BaseMessage], tools: list | None = None) -> int:
        bound = self.model.bind_tools(tools, **self.cap1) if tools else self.model.bind(**self.cap1)
        async with self.sem:
            for attempt in range(3):
                try:
                    ai = await bound.ainvoke(messages)
                    self.calls += 1
                    return ai.usage_metadata["input_tokens"]
                except Exception:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(2 * (attempt + 1))
        raise AssertionError("unreachable")


def build_contexts(pools: dict[str, list[str]], tools: list[tuple[str, dict, str]], evidence: list[dict]) -> list[dict]:
    """N_CONTEXTS agent-shaped contexts: earlier turns, current message, materials. Chinese share varies by thirds."""
    rng = random.Random(SEED)
    contexts = []
    for i in range(N_CONTEXTS):
        zh_share = (0.9, 0.5, 0.1)[i * 3 // N_CONTEXTS]
        user = lambda: rng.choice(pools["zh_user"] if rng.random() < zh_share else pools["en_user"])  # noqa: E731
        messages: list[BaseMessage] = []
        for t in range(rng.randint(2, 7)):
            messages.append(HumanMessage(user()))
            if rng.random() < 0.5:
                name, args, content = rng.choice(tools)
                call_id = f"call_{i}_{t}"
                messages.append(AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}]))
                messages.append(ToolMessage(content, tool_call_id=call_id, name=name))
            messages.append(AIMessage(rng.choice(pools["en_reply"])))
        messages.append(HumanMessage(user()))
        k = rng.choice((0, 0, 3, 5, 10))
        if k:
            cites = numbered(rng.sample(evidence, k))
            materials = materials_message(
                summary=None, resolved=rng.choice(pools["en_user"]), refund=None,
                evidence=evidence_text(rng.choice(pools["en_user"]), cites),
            )
            messages.append(materials)
        zh_chars = sum(len(_CJK.findall(m.content)) for m in messages if isinstance(m.content, str))
        contexts.append({"id": f"ctx-{i:02d}", "zh_share": zh_share, "messages": messages, "zh_chars": zh_chars})
    return contexts


def fmt_pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--divisor", type=float, default=None, help="divisor to evaluate besides the fit (default: config)")
    args = parser.parse_args()
    settings = get_settings()
    current = args.divisor or settings.token_chars_per_token
    probe = Probe(settings)
    started = datetime.now()

    pools = load_text_pools()
    tools = await load_tool_results(settings)
    evidence = await load_evidence(settings)
    print(f"model {settings.llm_model}; pools zh_user={len(pools['zh_user'])} en_user={len(pools['en_user'])} "
          f"en_reply={len(pools['en_reply'])} tool_json={len(tools)} evidence={len(evidence)}")

    # 1. Per-type ratios (overhead = a one-character user message).
    base = await probe.input_tokens([HumanMessage("x")])
    blocks = {
        "Chinese user text": "\n".join(pools["zh_user"]),
        "English user text": "\n".join(pools["en_user"]),
        "English replies": "\n".join(pools["en_reply"]),
        "Tool JSON": "\n".join(c for _, _, c in tools),
        "Evidence lines": evidence_text("", numbered(evidence)),
    }
    system = build_agent_prompt(settings.shop_name, settings.agent_name)
    blocks["System prompt (text)"] = system.content
    type_tokens = await asyncio.gather(*(probe.input_tokens([HumanMessage(b)]) for b in blocks.values()))
    per_type = []
    for (label, block), t in zip(blocks.items(), type_tokens, strict=True):
        tok = t - base + 1
        per_type.append((label, len(block), tok, len(block) / tok))

    # 2. Fit on agent-shaped contexts.
    contexts = build_contexts(pools, tools, evidence)
    ys = await asyncio.gather(*(probe.input_tokens(c["messages"]) for c in contexts))
    xs = [estimator_chars(c["messages"]) for c in contexts]
    adj = [y - EXTRA_PER_MESSAGE * len(c["messages"]) for y, c in zip(ys, contexts, strict=True)]
    fitted = sum(x * x for x in xs) / sum(x * a for x, a in zip(xs, adj, strict=True))
    per_ctx_ratio = [x / a for x, a in zip(xs, adj, strict=True)]

    def errors(divisor: float) -> list[float]:
        return [
            count_tokens_approximately(c["messages"], chars_per_token=divisor) / y - 1
            for c, y in zip(contexts, ys, strict=True)
        ]

    candidates = sorted({1.5, round(current, 2), round(fitted, 2), math.floor(min(per_ctx_ratio) * 10) / 10})
    err_by_div = {d: errors(d) for d in candidates}

    # 3. Estimate checks.
    probe_user = [HumanMessage("x")]
    agent_tools = [*(build_registry(settings).get(n) for n in AGENT_TOOL_NAMES), offer_human_options]
    refund_tools = [*agent_tools, record_refund_verdict]
    registry_tools = build_registry(settings).bind_schemas()
    sys_only = await probe.input_tokens([system, *probe_user]) - base
    tool_sets = {"agent (4 tools)": agent_tools, "refund (5 tools)": refund_tools, "self-check registry (5 tools)": registry_tools}
    sys_rows = []
    for label, ts in tool_sets.items():
        real = await probe.input_tokens([system, *probe_user], tools=ts) - base
        schema_json = json.dumps([convert_to_openai_tool(t) for t in ts], ensure_ascii=False)
        est = {
            d: count_tokens_approximately([system], chars_per_token=d) + math.ceil(len(schema_json) / d)
            for d in candidates
        }
        sys_rows.append((label, real, len(schema_json), est))

    longest = sorted(evidence, key=lambda c: len(c["question"]) + len(c["answer"]), reverse=True)[: settings.rerank_top_k]
    top_block = evidence_text("", numbered(longest))
    top_real = await probe.input_tokens([HumanMessage(top_block)]) - base + 1
    ev_tok_all = next(t for label, _, t, _ in per_type if label == "Evidence lines")
    ev_avg_real = ev_tok_all / len(evidence)
    ev_max_real = top_real / len(longest)
    line_lens = [len(f"[10] Q: {c['question']} A: {c['answer']}") for c in evidence]

    # 4. Agent-path calls with the real output cap.
    cap = output_cap_kwargs(probe.model, settings.max_output_tokens)
    agent_model = probe.model.bind_tools(agent_tools, **cap)
    policy = [c for c in evidence if "return" in (c["question"] + c["answer"]).lower()][:5]
    out_rows = []
    for question in ("Can I still return an item I received three weeks ago?", "退货的运费由谁承担？"):
        mat = materials_message(summary=None, resolved=None, refund=None,
                                evidence=evidence_text(question, numbered(policy)))
        ai = await agent_model.ainvoke([system, HumanMessage(question), mat])
        probe.calls += 1
        u = ai.usage_metadata or {}
        out_rows.append((question, u.get("input_tokens"), u.get("output_tokens"),
                         ai.response_metadata.get("finish_reason"), bool(re.search(r"\[\d+\]", ai.text))))

    # Report.
    stamp = started.strftime("%Y%m%d-%H%M%S")
    L: list[str] = [f"# Token calibration {stamp}", ""]
    L += [f"- Model: {settings.llm_model}; upstream calls: {probe.calls}; config divisor: {current}",
          f"- Request overhead (one-character user message): {base} input tokens", ""]
    L += ["## Per content type", "", "| Content | chars | upstream tokens | chars/token |", "|---|---|---|---|"]
    L += [f"| {lab} | {c} | {t} | {r:.2f} |" for lab, c, t, r in per_type]
    L += ["", "## Fit on agent-shaped contexts", ""]
    L += [f"- {len(contexts)} contexts (Chinese user share 0.9 / 0.5 / 0.1 by thirds; tool calls; materials with 0-10 evidence items)",
          f"- Least squares through the origin: **chars_per_token = {fitted:.3f}**",
          f"- Per-context ratio: min {min(per_ctx_ratio):.2f}, median {statistics.median(per_ctx_ratio):.2f}, max {max(per_ctx_ratio):.2f}",
          "", "Estimator error per divisor (estimate / upstream - 1; negative = under-estimate):", "",
          "| divisor | mean | mean abs | worst under | worst over |", "|---|---|---|---|---|"]
    for d, e in err_by_div.items():
        L.append(f"| {d} | {fmt_pct(statistics.mean(e))} | {statistics.mean(abs(v) for v in e) * 100:.1f}% | "
                 f"{fmt_pct(min(e))} | {fmt_pct(max(e))} |")
    L += ["", "| context | zh share | msgs | Chinese chars | est. chars | upstream | ratio | " +
          " | ".join(f"err@{d}" for d in candidates) + " |", "|" + "---|" * (7 + len(candidates))]
    for j, (c, x, y, r) in enumerate(zip(contexts, xs, ys, per_ctx_ratio, strict=True)):
        L.append(f"| {c['id']} | {c['zh_share']} | {len(c['messages'])} | {c['zh_chars']} | {x} | {y} | {r:.2f} | " +
                 " | ".join(fmt_pct(err_by_div[d][j]) for d in candidates) + " |")
    L += ["", "## SYSTEM_PROMPT_TOKENS_EST check", "",
          f"- Config estimate: {settings.system_prompt_tokens_est}; system prompt alone (upstream): {sys_only}", "",
          "| tool set | upstream system+tools | schema JSON chars | " + " | ".join(f"est@{d}" for d in candidates) +
          " | drift of config est. vs upstream |", "|" + "---|" * (4 + len(candidates))]
    for lab, real, sj, est in sys_rows:
        drift = settings.system_prompt_tokens_est / real - 1
        flag = " **> 20%**" if abs(drift) > DRIFT_TOLERANCE else ""
        L.append(f"| {lab} | {real} | {sj} | " + " | ".join(str(est[d]) for d in candidates) + f" | {fmt_pct(drift)}{flag} |")
    L += ["", "## EVIDENCE_TOKENS_PER_ITEM check", "",
          f"- Config estimate: {settings.evidence_tokens_per_item} per item",
          f"- All {len(evidence)} chunks as evidence lines: {ev_tok_all} upstream tokens, **{ev_avg_real:.1f} per item**",
          f"- The {len(longest)} longest chunks (RERANK_TOP_K worst case): {top_real} tokens, **{ev_max_real:.1f} per item**",
          f"- Evidence line length: mean {statistics.mean(line_lens):.0f} chars, max {max(line_lens)} chars",
          "- Estimator per item (mean / max line): " + ", ".join(
              f"@{d}: {math.ceil(statistics.mean(line_lens) / d)} / {math.ceil(max(line_lens) / d)}" for d in candidates),
          f"- Drift of the config estimate vs the worst-case real per-item: "
          f"{fmt_pct(settings.evidence_tokens_per_item / ev_max_real - 1)}", ""]
    L += ["## Agent-path calls (real output cap)", "",
          f"MAX_OUTPUT_TOKENS={settings.max_output_tokens} sent as extra_body.max_tokens.", "",
          "| question | input_tokens | output_tokens | finish_reason | cites [n] |", "|---|---|---|---|---|"]
    L += [f"| {q} | {i} | {o} | {f} | {c} |" for q, i, o, f, c in out_rows]
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"tokens-{stamp}.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nreport: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
