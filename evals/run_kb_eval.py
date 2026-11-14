"""Retrieval eval: real KnowledgeService.search (BGE-M3 + Milvus + MySQL `done` rows) over
evals/kb_retrieval_cases.jsonl. Needs the Docker MySQL + Milvus and a built, vectorized KB.

A case is `{"query": ..., "expect_section": ...}`. `expect_section` holds one or more `|`-separated
fragments; a hit is a chunk whose section_path contains one of them (case-insensitive). Mined chunks
have no section_path, so their first question line is matched instead. `expect_section: null` marks an
out-of-KB query that the score threshold should block.

Reports Recall@1 / Recall@5 / MRR over the in-KB cases and, for thresholds 0.30-0.70 in 0.05 steps,
the in-KB Top-1 retention (top-1 score >= threshold) and the out-of-KB block rate (top-1 score <
threshold). Recommended threshold: the highest block rate among thresholds that keep >= 95% Top-1
retention; ties go to the lower threshold (more retention headroom).

Exit code 1 when Recall@5 < 0.90 or a postage-class case misses the delivery-charges chunk in the top 3.
"""

import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from app.core.config import get_settings
from app.db.engine import create_engine_from_url, make_session_factory
from app.knowledge.embedder import BgeM3Embedder
from app.knowledge.retriever import RetrievedChunk
from app.knowledge.service import KnowledgeService
from app.knowledge.vector_store import MilvusVectorStore

CASES = Path(__file__).parent / "kb_retrieval_cases.jsonl"
TOP_K = 5
THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(9)]
MIN_RETENTION = 0.95
RECALL5_TARGET = 0.90
POSTAGE_SECTION = "What are the delivery charges"  # cases expecting exactly this are the postage class
POSTAGE_TOP_N = 3


@dataclass
class CaseResult:
    query: str
    expect: str | None
    hits: list[RetrievedChunk]
    rank: int | None  # 1-based rank of the first expected chunk in the top-K, None if absent

    @property
    def top1(self) -> float:
        return self.hits[0].score if self.hits else 0.0


def _label(chunk: RetrievedChunk) -> str:
    return chunk.section_path or chunk.questions.splitlines()[0]


def _matches(chunk: RetrievedChunk, expect: str) -> bool:
    label = _label(chunk).lower()
    return any(fragment.strip().lower() in label for fragment in expect.split("|"))


def _rank(hits: list[RetrievedChunk], expect: str) -> int | None:
    return next((i for i, chunk in enumerate(hits, start=1) if _matches(chunk, expect)), None)


def build_service(settings) -> tuple[KnowledgeService, object]:
    engine = create_engine_from_url(settings.database_url)
    store = MilvusVectorStore(
        settings.milvus_uri, settings.milvus_collection, BgeM3Embedder.dim, timeout=settings.tool_timeout_seconds
    )
    embedder = BgeM3Embedder(settings.embedding_model_dir, settings.embedding_device, settings.hf_home)
    service = KnowledgeService(make_session_factory(engine), embedder, store, settings, extractor=None)
    return service, engine


def _short(text: str, width: int = 70) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


async def run_cases(service: KnowledgeService, cases: list[dict]) -> list[CaseResult]:
    results = []
    for c in cases:
        hits = await service.search(c["query"], top_k=TOP_K)  # min_score=0 inside search()
        expect = c["expect_section"]
        results.append(CaseResult(c["query"], expect, hits, _rank(hits, expect) if expect else None))
    return results


def report(results: list[CaseResult], current_min_score: float) -> int:
    in_kb = [r for r in results if r.expect]
    out_kb = [r for r in results if not r.expect]

    print(f"\n{'query':<22}{'rank':>5}{'top1':>7}{'hit':>7}  top-1 chunk")
    for r in in_kb:
        hit_score = r.hits[r.rank - 1].score if r.rank else 0.0
        rank = str(r.rank) if r.rank else "-"
        top = _short(_label(r.hits[0])) if r.hits else "(none)"
        print(f"{r.query:<22}{rank:>5}{r.top1:>7.3f}{hit_score:>7.3f}  {top}")
    print("\nout-of-KB queries:")
    for r in out_kb:
        top = _short(_label(r.hits[0])) if r.hits else "(none)"
        print(f"{r.query:<22}{'':>5}{r.top1:>7.3f}{'':>7}  {top}")

    n = len(in_kb)
    recall1 = sum(r.rank == 1 for r in in_kb) / n
    recall5 = sum(r.rank is not None for r in in_kb) / n
    mrr = sum(1 / r.rank for r in in_kb if r.rank) / n
    print(f"\nin-KB cases: {n}  out-of-KB cases: {len(out_kb)}  top_k: {TOP_K}")
    print(f"Recall@1: {recall1:.3f}  Recall@5: {recall5:.3f}  MRR: {mrr:.3f}")
    misses = [r.query for r in in_kb if r.rank is None]
    if misses:
        print(f"missed in top {TOP_K}: {', '.join(misses)}")

    postage = [r for r in in_kb if r.expect == POSTAGE_SECTION]
    postage_ok = [r for r in postage if r.rank is not None and r.rank <= POSTAGE_TOP_N]
    print(f"postage class in top {POSTAGE_TOP_N}: {len(postage_ok)}/{len(postage)}  ranks: "
          + ", ".join(f"{r.query}={r.rank or '-'}" for r in postage))

    print(f"\n{'threshold':>9}  {'in-KB top-1 kept':>16}  {'correct hit kept':>16}  {'out-of-KB blocked':>17}")
    rows = []
    for t in THRESHOLDS:
        kept = sum(r.top1 >= t for r in in_kb) / n
        correct_kept = sum(r.rank is not None and r.hits[r.rank - 1].score >= t for r in in_kb) / n
        blocked = sum(r.top1 < t for r in out_kb) / len(out_kb) if out_kb else 0.0
        rows.append((t, kept, blocked))
        print(f"{t:>9.2f}  {kept:>16.1%}  {correct_kept:>16.1%}  {blocked:>17.1%}")
    eligible = [row for row in rows if row[1] >= MIN_RETENTION]
    if eligible:
        best = max(eligible, key=lambda row: (row[2], -row[0]))
        print(f"\nrecommended KB_MIN_SCORE: {best[0]:.2f} (top-1 kept {best[1]:.1%}, out-of-KB blocked {best[2]:.1%})")
    else:
        print(f"\nno threshold keeps >= {MIN_RETENTION:.0%} of in-KB top-1 hits")
    lowest_in = min(r.top1 for r in in_kb)
    highest_out = max((r.top1 for r in out_kb), default=0.0)
    print(f"lowest in-KB top-1: {lowest_in:.3f}  highest out-of-KB top-1: {highest_out:.3f}  "
          f"current KB_MIN_SCORE: {current_min_score:.2f}")

    ok = recall5 >= RECALL5_TARGET and len(postage_ok) == len(postage)
    print("RESULT:", "PASS" if ok else "FAIL",
          f"(targets: Recall@5 >= {RECALL5_TARGET:.0%}, postage class all in top {POSTAGE_TOP_N})")
    return 0 if ok else 1


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    service, engine = build_service(settings)
    try:
        status = await service.status()
        print(f"KB: done {status.done}, pending {status.pending}, milvus {status.milvus_count}, "
              f"consistent {'yes' if status.consistent else 'no'}; "
              f"KB_CHUNK_MAX_CHARS={settings.kb_chunk_max_chars}")
        results = await run_cases(service, cases)
    finally:
        await engine.dispose()
    return report(results, settings.kb_min_score)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
