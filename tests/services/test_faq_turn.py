import asyncio
import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from app.knowledge.citations import Citation
from app.knowledge.self_check import FaqCheck, SelfCheckResult, build_self_checker
from app.repositories.messages import LowConfidenceRow
from app.services.faq_turn import (
    FaqCall,
    FaqOutcome,
    assess,
    build_follow_up,
    neutralize_history,
    refusal_instruction,
    renumber,
)
from app.tools.registry import ToolResult


def item(n: int, chunk_id: int) -> dict:
    return {
        "n": n,
        "chunk_id": chunk_id,
        "section_path": f"S > {chunk_id}",
        "question": f"Q{chunk_id}?",
        "answer": f"A{chunk_id}",
    }


def sufficient_payload(question: str, chunk_ids: list[int]) -> dict:
    return {
        "ok": True,
        "evidence": "sufficient",
        "standard_question": question,
        "items": [item(n, c) for n, c in enumerate(chunk_ids, start=1)],
    }


def low_payload(question: str, top_score: float | None = 0.12, threshold: float = 0.3) -> dict:
    return {
        "ok": True,
        "evidence": "low_confidence",
        "standard_question": question,
        "top_score": top_score,
        "threshold": threshold,
        "items": [],
        "message": "No reliable FAQ evidence.",
    }


def faq_result(call_id: str, payload: dict) -> ToolResult:
    return ToolResult(call_id, "query_faq", payload["ok"], json.dumps(payload))


def checker_returning(checks: dict[str, FaqCheck], seen: list | None = None):
    async def check(raw_question: str, calls: list[FaqCall]) -> dict[str, FaqCheck]:
        if seen is not None:
            seen.append((raw_question, [c.call_id for c in calls]))
        return {c.call_id: checks.get(c.call_id, FaqCheck(c.call_id, True, "ok")) for c in calls}

    return check


# --- renumber -----------------------------------------------------------


def test_two_faq_calls_numbered_continuously():
    results = [
        faq_result("c1", sufficient_payload("What are the delivery charges?", [11, 12, 13])),
        faq_result("c2", sufficient_payload("Can I return an opened item?", [21, 22, 23])),
    ]
    renumbered, calls, citations = renumber(results)

    first = json.loads(renumbered[0].content)["items"]
    second = json.loads(renumbered[1].content)["items"]
    assert [i["n"] for i in first] == [1, 2, 3]
    assert [i["n"] for i in second] == [4, 5, 6]
    assert [i["chunk_id"] for i in second] == [21, 22, 23]
    assert [c.to_dict() for c in citations] == first + second
    assert [c.call_id for c in calls] == ["c1", "c2"]
    assert calls[1].question == "Can I return an opened item?"
    assert calls[1].payload["items"] == second


def test_renumber_leaves_other_results_untouched():
    order = ToolResult("c0", "query_order", True, json.dumps({"ok": True, "found": True}))
    failed = ToolResult("c2", "query_faq", False, json.dumps({"ok": False, "error": "down"}))
    low = faq_result("c3", low_payload("Weather?"))
    suff = faq_result("c4", sufficient_payload("Returns?", [5, 6]))
    renumbered, calls, citations = renumber([order, failed, low, suff])
    assert renumbered[:3] == [order, failed, low]
    assert [i["n"] for i in json.loads(renumbered[3].content)["items"]] == [1, 2]
    assert [c.call_id for c in calls] == ["c3", "c4"]  # failed calls are not FAQ calls
    assert [c.n for c in citations] == [1, 2]


# --- assess -------------------------------------------------------------


async def test_low_conf_call_goes_to_pool():
    _, calls, _ = renumber([faq_result("c1", low_payload("What is the weather?", 0.12, 0.3))])
    seen: list = []
    outcome = await assess("whats the weather like", calls, checker_returning({}, seen))
    assert seen == []  # nothing sufficient: the self-checker is not called
    reason = "top1 rerank score 0.12 < threshold 0.30; standard question: What is the weather?"
    assert outcome.refused == [("c1", "retrieval_low_conf", reason)]
    assert outcome.pool_rows == [
        LowConfidenceRow("whats the weather like", "retrieval_low_conf", f"What is the weather?: {reason}")
    ]
    assert outcome.citations == []


async def test_low_conf_without_results_says_no_results():
    _, calls, _ = renumber([faq_result("c1", low_payload("Weather?", None, 0.3))])
    outcome = await assess("weather", calls, checker_returning({}))
    assert outcome.refused == [("c1", "retrieval_low_conf", "no results; standard question: Weather?")]


async def test_self_check_false_goes_to_pool():
    _, calls, citations = renumber([faq_result("c1", sufficient_payload("Do you ship to Mars?", [1, 2]))])
    seen: list = []
    checker = checker_returning({"c1": FaqCheck("c1", False, "Evidence covers domestic delivery only.")}, seen)
    outcome = await assess("do u ship to mars", calls, checker, citations)
    assert seen == [("do u ship to mars", ["c1"])]
    assert outcome.refused == [("c1", "self_check", "Evidence covers domestic delivery only.")]
    assert outcome.pool_rows == [
        LowConfidenceRow(
            "do u ship to mars", "self_check", "Do you ship to Mars?: Evidence covers domestic delivery only."
        )
    ]
    # The model saw these numbers, so the citations mapping carries them (the refusal instruction stops citing).
    assert outcome.citations == citations


async def test_mixed_turn_refuses_only_failed_call():
    _, calls, citations = renumber(
        [
            faq_result("c1", sufficient_payload("Delivery charges?", [1, 2])),
            faq_result("c2", sufficient_payload("Do you ship to Mars?", [3, 4])),
        ]
    )
    checker = checker_returning({"c2": FaqCheck("c2", False, "Not covered.")})
    outcome = await assess("delivery cost and mars?", calls, checker, citations)
    assert [r[0] for r in outcome.refused] == ["c2"]
    assert [c.n for c in outcome.citations] == [1, 2, 3, 4]  # every visible number, no gaps
    assert outcome.citations == citations
    assert refusal_instruction(outcome) is not None


async def test_pool_rows_one_per_source():
    _, calls, _ = renumber(
        [
            faq_result("c1", low_payload("Weather?", 0.1, 0.3)),
            faq_result("c2", low_payload("Stock price?", 0.05, 0.3)),
            faq_result("c3", sufficient_payload("Mars?", [7])),
        ]
    )
    checker = checker_returning({"c3": FaqCheck("c3", False, "Not covered.")})
    outcome = await assess("raw", calls, checker)
    assert [r.source for r in outcome.pool_rows] == ["retrieval_low_conf", "self_check"]
    low_row = outcome.pool_rows[0]
    assert low_row.raw_question == "raw"
    assert low_row.reason.startswith("Weather?: top1 rerank score 0.10 < threshold 0.30")
    assert "; Stock price?: top1 rerank score 0.05 < threshold 0.30" in low_row.reason
    assert outcome.pool_rows[1].reason == "Mars?: Not covered."


async def test_self_check_failure_counts_as_useful(caplog):
    class BrokenStructuredModel:
        def with_structured_output(self, schema, method=None):
            def run(_):
                raise TimeoutError("upstream timed out")

            return RunnableLambda(run)

    checker = build_self_checker(BrokenStructuredModel(), "function_calling", timeout=5)
    _, calls, citations = renumber([faq_result("c1", sufficient_payload("Delivery charges?", [1]))])
    checks = await checker("delivery?", calls)
    assert checks == {"c1": FaqCheck("c1", True, "self-check unavailable")}
    assert "self-check" in caplog.text

    outcome = await assess("delivery?", calls, checker, citations)
    assert outcome.refused == []
    assert outcome.pool_rows == []
    assert [c.n for c in outcome.citations] == [1]


async def test_self_check_timeout_fails_open(caplog):
    class SlowModel:
        def with_structured_output(self, schema, method=None):
            async def run(_):
                await asyncio.sleep(1)
                return SelfCheckResult(checks=[])

            return RunnableLambda(run)

    checker = build_self_checker(SlowModel(), "function_calling", timeout=0.05)
    _, calls, _ = renumber([faq_result("c1", sufficient_payload("Delivery charges?", [1]))])
    with caplog.at_level("WARNING", logger="app.knowledge.self_check"):
        checks = await checker("delivery?", calls)
    assert checks == {"c1": FaqCheck("c1", True, "self-check unavailable")}
    warned = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warned) == 1 and warned[0].startswith("self-check failed")  # one fail-open, counted once


async def test_self_check_empty_result_warns(caplog):
    class EmptyModel:
        def with_structured_output(self, schema, method=None):
            return RunnableLambda(lambda _: SelfCheckResult(checks=[]))

    checker = build_self_checker(EmptyModel(), "function_calling", timeout=5)
    _, calls, _ = renumber(
        [
            faq_result("c1", sufficient_payload("Delivery charges?", [1])),
            faq_result("c2", sufficient_payload("Returns?", [2])),
        ]
    )
    with caplog.at_level("WARNING", logger="app.knowledge.self_check"):
        checks = await checker("delivery and returns", calls)
    assert checks == {
        "c1": FaqCheck("c1", True, "self-check unavailable"),
        "c2": FaqCheck("c2", True, "self-check unavailable"),
    }
    warned = [r for r in caplog.records if r.levelname == "WARNING"]
    assert [r.getMessage() for r in warned] == [
        "self-check returned no verdict for lookup c1; treating it as useful",
        "self-check returned no verdict for lookup c2; treating it as useful",
    ]


async def test_self_check_missing_call_id_counts_as_useful(caplog):
    class PartialModel:
        def __init__(self):
            self.schema = self.method = None
            self.seen: list[str] = []

        def with_structured_output(self, schema, method=None):
            self.schema, self.method = schema, method

            def run(prompt_value):
                self.seen.append(prompt_value.to_string())
                return SelfCheckResult(checks=[{"call_id": "c1", "useful": False, "reason": " Off topic. "}])

            return RunnableLambda(run)

    model = PartialModel()
    checker = build_self_checker(model, "json_schema", timeout=5)
    _, calls, _ = renumber(
        [
            faq_result("c1", sufficient_payload("Mars?", [1])),
            faq_result("c2", sufficient_payload("Delivery charges?", [2])),
        ]
    )
    checks = await checker("mars and delivery", calls)
    assert model.schema is SelfCheckResult and model.method == "json_schema"
    assert checks["c1"] == FaqCheck("c1", False, "Off topic.")
    assert checks["c2"] == FaqCheck("c2", True, "self-check unavailable")
    rendered = model.seen[0]
    assert "mars and delivery" in rendered and "c2" in rendered and "[2]" in rendered and "A2" in rendered
    assert "self-check" in caplog.text


# --- refusal & follow-up ------------------------------------------------


async def test_refusal_instruction_none_when_all_answered():
    _, calls, _ = renumber([faq_result("c1", sufficient_payload("Delivery charges?", [1]))])
    outcome = await assess("delivery?", calls, checker_returning({}))
    assert refusal_instruction(outcome) is None
    assert refusal_instruction(FaqOutcome([], [], [])) is None


async def test_refusal_instruction_lists_refused_sub_questions():
    _, calls, _ = renumber(
        [
            faq_result("c1", sufficient_payload("Delivery charges?", [1])),
            faq_result("c2", low_payload("Do you ship to Mars?")),
        ]
    )
    outcome = await assess("raw", calls, checker_returning({}))
    instruction = refusal_instruction(outcome)
    assert isinstance(instruction, SystemMessage)
    text = instruction.content
    assert "Do you ship to Mars?" in text
    assert "Delivery charges?" not in text
    assert "cannot confirm" in text
    assert "general knowledge" in text
    assert "ticket" in text
    assert "[n]" in text


async def test_build_follow_up_appends_refusal_last():
    base = [SystemMessage("sys"), HumanMessage("hi")]
    ai = AIMessage("", tool_calls=[{"id": "c1", "name": "query_faq", "args": {}, "type": "tool_call"}])
    results, calls, _ = renumber([faq_result("c1", low_payload("Mars?"))])
    tool_messages = [r.to_message() for r in results]
    outcome = await assess("raw", calls, checker_returning({}))

    follow_up = build_follow_up(base, ai, tool_messages, outcome)
    assert follow_up[:4] == [*base, ai, *tool_messages]
    assert follow_up[4] == refusal_instruction(outcome)
    assert isinstance(tool_messages[0], ToolMessage)

    answered = FaqOutcome([Citation(1, 1, None, "q", "a")], [], [])
    assert build_follow_up(base, ai, tool_messages, answered) == [*base, ai, *tool_messages]


def test_neutralize_history_renames_faq_numbers_and_strips_markers():
    faq = {"ok": True, "evidence": "sufficient", "standard_question": "Q?", "items": [item(1, 7), item(2, 8)]}
    other = {"ok": True, "items": [{"n": 1, "sku": "X"}]}
    history = [
        HumanMessage("shipping and stock?"),
        AIMessage(
            "",
            tool_calls=[
                {"id": "c1", "name": "query_faq", "args": {"question": "Q?"}, "type": "tool_call"},
                {"id": "c2", "name": "query_product", "args": {}, "type": "tool_call"},
            ],
        ),
        ToolMessage(json.dumps(faq), tool_call_id="c1"),
        ToolMessage(json.dumps(other), tool_call_id="c2"),
        ToolMessage("not json", tool_call_id="c1"),
        AIMessage("Free over $50 [1][2]. Returns in 30 days [1, 3]. Fees apply [2]."),
    ]
    out = neutralize_history(history)

    assert [type(m) for m in out] == [type(m) for m in history]
    assert out[1].tool_calls == history[1].tool_calls
    items = json.loads(out[2].content)["items"]
    assert [i.get("ref") for i in items] == [1, 2] and all("n" not in i for i in items)
    assert out[2].tool_call_id == "c1"
    assert json.loads(out[3].content) == other  # not a query_faq result: untouched
    assert out[4].content == "not json"
    assert out[5].content == "Free over $50. Returns in 30 days. Fees apply."
    # The input is not modified.
    assert json.loads(history[2].content)["items"][0]["n"] == 1
    assert history[5].content.endswith("[2].")
