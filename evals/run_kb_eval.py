"""Chapter 3 retrieval eval: the dense-only KnowledgeRetriever (BGE-M3 + Milvus + MySQL `done` rows, no
score floor) over evals/kb_retrieval_cases.jsonl. Chapter 4's hybrid pipeline has its own eval. Needs the Docker MySQL + Milvus and a built, vectorized KB.

A case is `{"query": ..., "expect_section": ..., "kind": "verbatim" | "rephrased"}`. `kind` (in-KB cases
only): `verbatim` when every content word of the query appears in a heading or question line of an expected
chunk (e.g. "cancel order" vs "How do I cancel my order?"), `rephrased` otherwise (partial or no overlap).
`expect_section` holds one or more `|`-separated fragments; a hit is a chunk whose section_path contains
one of them (case-insensitive). Mined chunks
have no section_path, so their first question line is matched instead. `expect_section: null` marks an
out-of-KB query that the score threshold should block.

Reports Recall@1 / Recall@5 / MRR over the in-KB cases (overall and per kind) and, for thresholds
0.30-0.70 in 0.05 steps plus 0.40-0.56 in 0.02 steps, the in-KB Top-1 retention (top-1 score >=
threshold), the out-of-KB block rate (top-1 score < threshold) and the out-of-KB queries that still pass.
Recommended threshold: the highest block rate among thresholds that keep >= 95% Top-1 retention; ties go
to the lower threshold (more retention headroom).

Exit code 1 when Recall@5 < 0.90 or a postage-class case misses the delivery-charges chunk in the top 3.
"""

import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncEngine

from app.core.config import get_settings
from app.db.engine import create_engine_from_url, make_session_factory
from app.knowledge.embedder import BgeM3Embedder
from app.knowledge.retriever import KnowledgeRetriever, RetrievedChunk
from app.knowledge.vector_store import MilvusVectorStore
from app.knowledge.vectorize import kb_status
from evals.harness import require_knowledge

CASES = Path(__file__).parent / "kb_retrieval_cases.jsonl"
TOP_K = 5
THRESHOLDS = sorted(
    {round(0.30 + 0.05 * i, 2) for i in range(9)} | {round(0.40 + 0.02 * i, 2) for i in range(9)}
)
KINDS = ("verbatim", "rephrased")
MIN_RETENTION = 0.95
RECALL5_TARGET = 0.90
POSTAGE_SECTION = "What are the delivery charges"  # cases expecting exactly this are the postage class
POSTAGE_TOP_N = 3


@dataclass
class CaseResult:
    query: str
    expect: str | None
    kind: str | None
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


def _metrics(results: list[CaseResult]) -> tuple[float, float, float]:
    n = len(results)
    recall1 = sum(r.rank == 1 for r in results) / n
    recall5 = sum(r.rank is not None for r in results) / n
    mrr = sum(1 / r.rank for r in results if r.rank) / n
    return recall1, recall5, mrr


def build_retriever(settings) -> tuple[KnowledgeRetriever, MilvusVectorStore, AsyncEngine]:
    store = MilvusVectorStore(
        settings.milvus_uri, settings.milvus_collection, BgeM3Embedder.dim, timeout=settings.tool_timeout_seconds
    )
    require_knowledge(store, settings)  # exits with a clear message when Milvus is down or empty
    engine = create_engine_from_url(settings.database_url)
    embedder = BgeM3Embedder(settings.embedding_model_dir, settings.embedding_device, settings.hf_home)
    # min_score=0: every hit with its score, so the threshold sweep below sees the weak ones too.
    retriever = KnowledgeRetriever(
        make_session_factory(engine), embedder, store, top_k=TOP_K, min_score=0
    )
    return retriever, store, engine


def _short(text: str, width: int = 70) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


async def run_cases(retriever: KnowledgeRetriever, cases: list[dict]) -> list[CaseResult]:
    results = []
    for c in cases:
        hits = await retriever.search(c["query"], top_k=TOP_K)
        expect = c["expect_section"]
        results.append(
            CaseResult(c["query"], expect, c.get("kind"), hits, _rank(hits, expect) if expect else None)
        )
    return results


def report(results: list[CaseResult], current_min_score: float) -> int:
    in_kb = [r for r in results if r.expect]
    out_kb = [r for r in results if not r.expect]

    print(f"\n{'query':<22}{'kind':<10}{'rank':>5}{'top1':>7}{'hit':>7}  top-1 chunk")
    for r in in_kb:
        hit_score = r.hits[r.rank - 1].score if r.rank else 0.0
        rank = str(r.rank) if r.rank else "-"
        top = _short(_label(r.hits[0])) if r.hits else "(none)"
        print(f"{r.query:<22}{r.kind or '?':<10}{rank:>5}{r.top1:>7.3f}{hit_score:>7.3f}  {top}")
    print("\nout-of-KB queries:")
    for r in out_kb:
        top = _short(_label(r.hits[0])) if r.hits else "(none)"
        print(f"{r.query:<22}{'':<10}{'':>5}{r.top1:>7.3f}{'':>7}  {top}")

    n = len(in_kb)
    print(f"\nin-KB cases: {n}  out-of-KB cases: {len(out_kb)}  top_k: {TOP_K}")
    recall1, recall5, mrr = _metrics(in_kb)
    print(f"{'overall':<10}n={n:<3} Recall@1: {recall1:.3f}  Recall@5: {recall5:.3f}  MRR: {mrr:.3f}")
    for kind in KINDS:
        subset = [r for r in in_kb if r.kind == kind]
        if subset:
            k1, k5, kmrr = _metrics(subset)
            print(f"{kind:<10}n={len(subset):<3} Recall@1: {k1:.3f}  Recall@5: {k5:.3f}  MRR: {kmrr:.3f}")
    # What query_faq really returns: the expected chunk must also clear the current score floor.
    served = [r for r in in_kb if r.rank is not None and r.hits[r.rank - 1].score >= current_min_score]
    print(f"Recall@5 after KB_MIN_SCORE={current_min_score:.2f}: {len(served) / n:.3f}"
          f" ({len(served)}/{n}; below the floor: "
          + (", ".join(r.query for r in in_kb if r not in served) or "none") + ")")
    misses = [r.query for r in in_kb if r.rank is None]
    if misses:
        print(f"missed in top {TOP_K}: {', '.join(misses)}")

    postage = [r for r in in_kb if r.expect == POSTAGE_SECTION]
    postage_ok = [r for r in postage if r.rank is not None and r.rank <= POSTAGE_TOP_N]
    print(f"postage class in top {POSTAGE_TOP_N}: {len(postage_ok)}/{len(postage)}  ranks: "
          + ", ".join(f"{r.query}={r.rank or '-'}" for r in postage))

    print(f"\n{'threshold':>9}  {'in-KB top-1 kept':>16}  {'correct hit kept':>16}  {'out-of-KB blocked':>17}"
          "  out-of-KB still passing / in-KB top-1 lost")
    rows = []
    for t in THRESHOLDS:
        kept = sum(r.top1 >= t for r in in_kb) / n
        correct_kept = sum(r.rank is not None and r.hits[r.rank - 1].score >= t for r in in_kb) / n
        blocked = sum(r.top1 < t for r in out_kb) / len(out_kb) if out_kb else 0.0
        rows.append((t, kept, blocked))
        leaks = ", ".join(f"{r.query} {r.top1:.3f}" for r in sorted(out_kb, key=lambda r: -r.top1)
                          if r.top1 >= t)
        lost = ", ".join(f"{r.query} {r.top1:.3f}" for r in sorted(in_kb, key=lambda r: r.top1)
                         if r.top1 < t)
        print(f"{t:>9.2f}  {kept:>16.1%}  {correct_kept:>16.1%}  {blocked:>17.1%}"
              f"  pass: {leaks or '-'}" + (f" | lost: {lost}" if lost else ""))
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
    retriever, store, engine = build_retriever(settings)
    try:
        status = await kb_status(make_session_factory(engine), store)
        print(f"KB: done {status.done}, pending {status.pending}, milvus {status.milvus_count}, "
              f"consistent {'yes' if status.consistent else 'no'}; "
              f"KB_CHUNK_MAX_CHARS={settings.kb_chunk_max_chars}")
        results = await run_cases(retriever, cases)
    finally:
        await engine.dispose()
    return report(results, settings.kb_min_score)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
