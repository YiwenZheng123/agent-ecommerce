"""Extraction eval: runs the real model over evals/extract_cases.jsonl."""

import asyncio
import json
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.services.extract_service import ExtractService, build_extraction_chain

CASES = Path(__file__).parent / "extract_cases.jsonl"


def _accepted(expected_type) -> list[str]:
    return expected_type if isinstance(expected_type, list) else [expected_type]


async def main() -> int:
    settings = get_settings()
    print(f"model: {settings.llm_model}  method: {settings.llm_structured_output_method}")
    model = get_chat_model(settings, temperature=0)
    service = ExtractService(
        build_extraction_chain(model, settings.llm_structured_output_method)
    )
    lines = CASES.read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]

    id_ok = type_ok = hallucinations = missing_ok = null_cases = errors = 0
    id_failed: list[str] = []
    print(f"{'id':<24}{'order_id exp / got':<34}{'type exp / got':<34}reason  result")
    for c in cases:
        exp = c["expected"]
        try:
            got = await service.extract(c["text"])
        except Exception as exc:
            errors += 1
            cause = repr(exc.__cause__) if exc.__cause__ else ""
            print(f"{c['id']:<24}ERROR {type(exc).__name__}: {exc} {cause}")
            continue
        o_ok = got.order_id == exp["order_id"]
        t_ok = got.request_type.value in _accepted(exp["request_type"])
        r_ok = (got.reason is not None) == exp["has_reason"]
        id_ok += o_ok
        if not o_ok:
            id_failed.append(c["id"])
        type_ok += t_ok
        if exp["order_id"] is None:
            null_cases += 1
            hallucinations += got.order_id is not None
            missing_ok += "order_id" in got.missing_fields
        flag = "ok" if (o_ok and t_ok and r_ok) else "DIFF"
        ids = f"{exp['order_id']} / {got.order_id}"
        types = "|".join(_accepted(exp["request_type"])) + " / " + got.request_type.value
        print(f"{c['id']:<24}{ids:<34}{types:<34}{'y' if r_ok else 'N':<8}{flag}")
        if c.get("note"):
            print(f"    note: {c['note']}")
        print(
            f"    expected_solution={got.expected_solution!r} reason={got.reason!r} "
            f"missing_fields={got.missing_fields}"
        )

    n = len(cases)
    type_acc = type_ok / n
    print(f"\norder_id accuracy: {id_ok}/{n}")
    print(f"request_type accuracy: {type_ok}/{n} = {type_acc:.2f}")
    print(f"hallucinations (expected null, got value): {hallucinations}")
    print(f"missing_fields lists order_id when absent: {missing_ok}/{null_cases}")
    print(f"errors: {errors}")
    if id_failed:
        print(f"order_id mismatches (must be exact): {id_failed}")
    fail = (
        hallucinations > 0
        or type_acc < 0.9
        or missing_ok < null_cases
        or errors > 0
        or id_ok < n
    )
    print("RESULT:", "FAIL" if fail else "PASS")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
