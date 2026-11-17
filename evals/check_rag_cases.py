"""Validate evals/rag_cases.jsonl against the real knowledge base (replaces TDD for this data task).

Checks (exit 1 with every problem listed when any fails):
- every id is unique, shaped like A01 and its letter matches the bucket;
- bucket sizes A~50 / B~40 / C~40 / D~30 / E~30 (+-5) and every bucket has easy, medium and hard cases;
- every `expect` fragment group matches at least one `done` chunk in MySQL (matching rule = ch03 `_matches`:
  case-insensitive substring of section_path, or of the first question line for mined chunks);
- D cases have `expect == []`; E cases have `len(sub_queries) == len(expect) >= 2`;
- B queries contain a literal model / spec token; queries are plain ASCII English.
Also prints, per expect element, how many chunks it matches and flags elements matching more than
MAX_MATCHES chunks (too loose to identify the intended chunk) unless the section is split into many chunks
by the chunker (ALLOW_MANY).
"""

import asyncio
import json
import re
import sys
from collections import Counter
from pathlib import Path

from sqlalchemy import select

from app.core.config import get_settings
from app.db.engine import create_engine_from_url, make_session_factory
from app.db.models import KnowledgeChunk
from app.knowledge.retriever import RetrievedChunk
from evals.run_kb_eval import _matches

CASES = Path(__file__).parent / "rag_cases.jsonl"
BUCKETS = {"A": "A_policy", "B": "B_model", "C": "C_colloquial", "D": "D_out_of_kb", "E": "E_multi"}
TARGET = {"A": 50, "B": 40, "C": 40, "D": 30, "E": 30}
TOLERANCE = 5
DIFFICULTIES = ("easy", "medium", "hard")
MAX_MATCHES = 3
ALLOW_MANY = ("regional delivery fees and times",)  # one section the chunker splits into 7 table chunks
PRODUCT_CATEGORIES = {"general", "electronics", "apparel", "home", "beauty", "sports", "books"}
MODEL_TOKEN = re.compile(
    r"\b(k8|m3|s2)\b|20000\s?mah|7-in-1|spf ?50|28 ?cm|750 ?ml|350 ?ml|6 ?mm|tablet air 10|3-pack|27-inch|\b4k\b"
    r"|1080p|11-17 inch|30 hours?|12 month|10% vitamin c",
    re.IGNORECASE,
)


def _as_chunk(row: KnowledgeChunk) -> RetrievedChunk:
    return RetrievedChunk(
        row.id, row.category, row.questions, row.answer, row.section_path, row.content_type, row.is_key_clause, 0.0
    )


def load_cases() -> list[dict]:
    return [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]


async def load_chunks() -> list[RetrievedChunk]:
    engine = create_engine_from_url(get_settings().database_url)
    try:
        async with make_session_factory(engine)() as session:
            rows = (await session.scalars(select(KnowledgeChunk).where(KnowledgeChunk.vectorize_status == "done"))).all()
        return [_as_chunk(r) for r in rows]
    finally:
        await engine.dispose()


def check(cases: list[dict], chunks: list[RetrievedChunk]) -> tuple[list[str], list[str]]:
    """Return (errors, loose-element warnings that are errors too); both lists are empty on success."""
    errors: list[str] = []
    seen: set[str] = set()
    sizes: Counter = Counter()
    grid: Counter = Counter()
    for c in cases:
        cid = c.get("id", "?")
        bucket = c.get("bucket")
        letter = cid[:1]
        if not re.fullmatch(r"[A-E]\d{2}", cid):
            errors.append(f"{cid}: id must look like A01")
        if cid in seen:
            errors.append(f"{cid}: duplicate id")
        seen.add(cid)
        if BUCKETS.get(letter) != bucket:
            errors.append(f"{cid}: id prefix does not match bucket {bucket!r}")
        sizes[letter] += 1
        if c.get("difficulty") not in DIFFICULTIES:
            errors.append(f"{cid}: bad difficulty {c.get('difficulty')!r}")
        grid[(letter, c.get("difficulty"))] += 1
        query = c.get("query")
        if not isinstance(query, str) or not query.strip() or not query.isascii():
            errors.append(f"{cid}: query must be a non-empty ASCII English string")
        cat = c.get("product_category")
        if cat is not None and cat not in PRODUCT_CATEGORIES:
            errors.append(f"{cid}: unknown product_category {cat!r}")
        expect = c.get("expect")
        if not isinstance(expect, list) or not all(isinstance(e, str) and e.strip() for e in expect):
            errors.append(f"{cid}: expect must be a list of non-empty strings")
            continue
        points = c.get("answer_points")
        if letter == "D":
            if expect:
                errors.append(f"{cid}: D case must have expect == []")
            if "sub_queries" in c:
                errors.append(f"{cid}: only E cases carry sub_queries")
            continue
        if not expect:
            errors.append(f"{cid}: expect must not be empty")
        if not isinstance(points, list) or not points:
            errors.append(f"{cid}: answer_points must be a non-empty list")
        if letter == "E":
            subs = c.get("sub_queries")
            if not isinstance(subs, list) or not (len(subs) == len(expect) >= 2):
                errors.append(f"{cid}: sub_queries must have the same length as expect and at least 2")
        elif "sub_queries" in c:
            errors.append(f"{cid}: only E cases carry sub_queries")
        if letter == "B" and not MODEL_TOKEN.search(query or ""):
            errors.append(f"{cid}: B query has no literal model / spec token: {query!r}")
        for el in expect:
            hits = [ch for ch in chunks if _matches(ch, el)]
            if not hits:
                errors.append(f"{cid}: expect element matches no done chunk: {el!r}")
            elif len(hits) > MAX_MATCHES and not any(a in el.lower() for a in ALLOW_MANY):
                errors.append(f"{cid}: expect element matches {len(hits)} chunks (> {MAX_MATCHES}), tighten: {el!r}")
    for letter, target in TARGET.items():
        if abs(sizes[letter] - target) > TOLERANCE:
            errors.append(f"bucket {letter}: {sizes[letter]} cases, expected {target} +-{TOLERANCE}")
        for d in DIFFICULTIES:
            if not grid[(letter, d)]:
                errors.append(f"bucket {letter}: no {d} case")
    return errors, []


def report_matches(cases: list[dict], chunks: list[RetrievedChunk]) -> None:
    print("\nexpect-element match counts (chunks matched per element):")
    dist: Counter = Counter()
    for c in cases:
        for el in c.get("expect", []):
            n = sum(_matches(ch, el) for ch in chunks)
            dist[n] += 1
            if n > MAX_MATCHES:
                print(f"  {c['id']}: {n} chunks  {el!r}" + ("  (allowed: split section)" if any(a in el.lower() for a in ALLOW_MANY) else ""))
    print("  matched-chunk count -> elements: " + ", ".join(f"{k}: {v}" for k, v in sorted(dist.items())))


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    cases = load_cases()
    chunks = await load_chunks()
    print(f"{len(cases)} cases, {len(chunks)} done chunks")
    if not chunks:
        print("FAIL: no done chunks in MySQL (run make kb-rebuild first)")
        return 1
    for letter, bucket in BUCKETS.items():
        diffs = Counter(c["difficulty"] for c in cases if c["id"][:1] == letter)
        print(f"{bucket:<13} n={sum(diffs.values()):<3} " + "  ".join(f"{d}={diffs[d]}" for d in DIFFICULTIES))
    overall = Counter(c["difficulty"] for c in cases)
    print("overall       " + "  ".join(f"{d}={overall[d]}" for d in DIFFICULTIES))
    report_matches(cases, chunks)
    errors, _ = check(cases, chunks)
    if errors:
        print(f"\nFAIL: {len(errors)} problem(s)")
        for e in errors:
            print("  -", e)
        return 1
    print("\nOK: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
