import logging

from app.core.config import Settings
from evals.rag_metrics import CaseRecord, GenerationRecord
from evals.run_rag_eval import RagEval, WarningCounter

CASE = {"id": "A01", "bucket": "A_policy", "query": "How long do refunds take?"}


class FailingLedger:
    def __init__(self) -> None:
        self.calls = 0

    async def record_fabrication(self, **kwargs) -> None:
        self.calls += 1
        raise RuntimeError("MySQL went away")


def make_runner(ledger) -> RagEval:
    settings = Settings(llm_api_key="k", _env_file=None)
    return RagEval(settings, None, None, strategies=["hybrid_rerank"], generation=False, ledger=ledger)  # type: ignore[arg-type]


async def test_ledger_write_failure_keeps_verdict_and_records_error():
    ledger = FailingLedger()
    rec = CaseRecord(CASE)
    rec.generation["hybrid_rerank"] = GenerationRecord(
        "answered", answer="Refunds take 3 days [1].", faithful=False, judge_reason="Evidence says 5-7 days."
    )
    await make_runner(ledger).record_ledger(rec, "hybrid_rerank")

    assert ledger.calls == 1
    g = rec.generation["hybrid_rerank"]
    assert g.status == "answered" and g.faithful is False and g.judge_reason == "Evidence says 5-7 days."
    assert len(rec.errors) == 1
    assert rec.errors[0].startswith("faith_cases ledger write: RuntimeError: MySQL went away")


def test_warning_counter_counts_prefixed_warnings_until_closed():
    logger = logging.getLogger("tests.warning_counter")
    counter = WarningCounter("tests.warning_counter", "self-check")
    logger.warning("self-check failed; treating every FAQ lookup as useful")
    logger.warning("self-check returned no verdict for lookup c1; treating it as useful")
    logger.warning("something else")
    logger.error("self-check error is not a fail-open warning")
    counter.close()
    logger.warning("self-check failed after close")
    assert counter.count == 2
