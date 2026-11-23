"""FAQ side of one chat turn: renumber evidence across query_faq calls, assess it, refuse, pool (spec 8.1-8.3)."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage

from app.knowledge.citations import Citation
from app.knowledge.self_check import SelfChecker
from app.repositories.messages import LowConfidenceRow
from app.tools.registry import ToolResult

FAQ_TOOL = "query_faq"
LOW_CONF = "retrieval_low_conf"
SELF_CHECK = "self_check"


@dataclass
class FaqCall:
    call_id: str
    question: str  # the payload's standard_question
    payload: dict  # the query_faq result JSON (renumbered when sufficient)


@dataclass
class FaqOutcome:
    citations: list[Citation]
    refused: list[tuple[str, str, str]]  # (call_id, source, reason)
    pool_rows: list[LowConfidenceRow]
    # Sub-question of each refused call, in `refused` order (what the refusal instruction names).
    refused_questions: list[str] = field(default_factory=list)


def renumber(tool_results: list[ToolResult]) -> tuple[list[ToolResult], list[FaqCall], list[Citation]]:
    """Number the evidence of all sufficient query_faq results of a turn as one sequence, in call order.

    Returns the results (sufficient FAQ ones rewritten), every successful query_faq call, and the citations.
    """
    out: list[ToolResult] = []
    calls: list[FaqCall] = []
    citations: list[Citation] = []
    max_n = 0
    for result in tool_results:
        payload = json.loads(result.content) if result.name == FAQ_TOOL and result.ok else None
        if not isinstance(payload, dict) or payload.get("ok") is not True:
            out.append(result)
            continue
        if payload.get("evidence") == "sufficient":
            offset = max_n
            items = [{**item, "n": item["n"] + offset} for item in payload["items"]]
            max_n = max([max_n, *(item["n"] for item in items)])
            payload = {**payload, "items": items}
            result = ToolResult(result.call_id, result.name, result.ok, json.dumps(payload))
            citations += [
                Citation(i["n"], i["chunk_id"], i["section_path"], i["question"], i["answer"]) for i in items
            ]
        out.append(result)
        calls.append(FaqCall(result.call_id, payload.get("standard_question", ""), payload))
    return out, calls, citations


def low_conf_reason(payload: dict, confidence: dict | None = None) -> str:
    question = payload.get("standard_question", "")
    if confidence is not None:
        return (
            f"evidence_confidence {confidence['value']:.2f} < {confidence['threshold']:.2f} "
            f"(top1 {confidence['top1']:.2f}, valid {confidence['n_valid']}, margin {confidence['margin']:.2f}, "
            f"key {int(confidence['key'])}); standard question: {question}"
        )
    score = payload.get("top_score")
    if score is None:
        return f"no results; standard question: {question}"
    return f"top1 rerank score {score:.2f} < threshold {payload['threshold']:.2f}; standard question: {question}"


async def assess(
    raw_question: str,
    faq_calls: list[FaqCall],
    self_checker: SelfChecker | None,
    citations: Sequence[Citation] = (),
) -> FaqOutcome:
    """Judge each FAQ call: low confidence and self-check failures are refused and pooled (one row per source).

    `citations` is renumber's output and becomes `FaqOutcome.citations` unchanged: every number the model sees
    stays in the mapping, also for refused calls (the refusal instruction alone keeps the model from citing them).
    `self_checker=None` skips the self-check (every sufficient call counts as useful).
    """
    sufficient = [c for c in faq_calls if c.payload.get("evidence") == "sufficient"]
    checks = await self_checker(raw_question, sufficient) if sufficient and self_checker is not None else {}

    refused: list[tuple[str, str, str]] = []
    questions: list[str] = []
    for call in faq_calls:
        if call.payload.get("evidence") == "low_confidence":
            refused.append((call.call_id, LOW_CONF, low_conf_reason(call.payload)))
            questions.append(call.question)
            continue
        check = checks.get(call.call_id)
        if check is not None and not check.useful:
            refused.append((call.call_id, SELF_CHECK, check.reason))
            questions.append(call.question)

    pool_rows = []
    for source in (LOW_CONF, SELF_CHECK):
        parts = [f"{q}: {reason}" for (_, s, reason), q in zip(refused, questions) if s == source]
        if parts:
            pool_rows.append(LowConfidenceRow(raw_question, source, "; ".join(parts)))
    return FaqOutcome(list(citations), refused, pool_rows, questions)


def refusal_instruction(outcome: FaqOutcome) -> SystemMessage | None:
    if not outcome.refused:
        return None
    listed = "\n".join(f'- "{q}"' for q in outcome.refused_questions)
    return SystemMessage(
        "FAQ evidence check: the FAQ evidence is NOT sufficient to answer these parts of the customer's message:\n"
        f"{listed}\n"
        "For each of these parts you must clearly tell the customer that you cannot confirm the answer. "
        "Do not answer them from general knowledge, assumptions or the FAQ entries returned for them, "
        "and do not put [n] citation markers on them. Offer to create a support ticket so a human colleague "
        "can follow up.\n"
        "Answer every other part of the message as usual, marking sentences that use FAQ evidence with [n]."
    )


# "[2]", "[1][3]" (two matches) and "[1, 3]", with the whitespace before the marker.
_CITATION_MARKER = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")


def _neutralize_faq_payload(content: str) -> str:
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return content
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        return content
    items = [
        {("ref" if key == "n" else key): value for key, value in item.items()} if isinstance(item, dict) else item
        for item in payload["items"]
    ]
    return json.dumps({**payload, "items": items})


def neutralize_history(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Earlier turns as the model sees them: their citation numbers must not collide with this turn's.

    Past query_faq results get each item's "n" renamed to "ref", past AI answers lose their [n] markers, so every
    [n] the model reads or writes this turn points at this turn's evidence. Returns copies; the stored history
    is not changed. query_faq results are recognised through the tool calls of the preceding AI messages.
    """
    faq_call_ids: set[str] = set()
    out: list[BaseMessage] = []
    for message in messages:
        if isinstance(message, AIMessage):
            faq_call_ids |= {c["id"] for c in message.tool_calls if c["name"] == FAQ_TOOL and c["id"]}
            if isinstance(message.content, str) and _CITATION_MARKER.search(message.content):
                message = message.model_copy(update={"content": _CITATION_MARKER.sub("", message.content)})
        elif isinstance(message, ToolMessage) and message.tool_call_id in faq_call_ids:
            if isinstance(message.content, str):
                message = message.model_copy(update={"content": _neutralize_faq_payload(message.content)})
        out.append(message)
    return out


def build_follow_up(
    base: list[BaseMessage], ai_call_msg: AIMessage, tool_messages: list[ToolMessage], outcome: FaqOutcome
) -> list[BaseMessage]:
    """Messages for the final answer: the turn so far plus, when something is refused, the refusal instruction."""
    instruction = refusal_instruction(outcome)
    return [*base, ai_call_msg, *tool_messages, *([instruction] if instruction else [])]
