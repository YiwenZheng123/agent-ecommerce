"""Dedup-threshold probe: replays the dedupe of `dedupe_and_promote` (read-only) on the staging rows mined
from the seed conversations, for thresholds 0.80-0.95 in 0.01 steps, and compares the outcome with the
`-- dedup-group` comments in data/kb/history_seed.sql.

Needs the Docker MySQL (seed conversations mined, i.e. `make kb-mine` has run) and the GPU model; Milvus
is not used. Nothing is written.

Replay: rows are processed in id order against the question lines of the document chunks (mined chunks
are left out, they are the output of an earlier dedupe). A row whose best reference similarity is >=
threshold is "known" (discarded, attributed to the best chunk); otherwise it merges into the most similar
earlier winner when that similarity is >= threshold; otherwise it is a new winner (kept).

A row is correct when it is absorbed by a chunk listed in its group's `known` fragments (every annotated
topic is already in the KB). A row kept as new, or merged into a winner of its own group, is a missed merge
(a redundant item, harmless). A wrong merge (absorbed by a chunk of another topic, or merged into a winner
of another group) loses knowledge and is the costly error. Pairwise agreement is the share of row pairs
whose same-cluster / different-cluster outcome matches the annotation.

The rows are also replayed against an empty KB (no reference chunks), which shows how genuinely new
knowledge would merge: there only same-group merges are right.

Recommended threshold: highest row accuracy among thresholds with zero wrong merges in both replays; ties
go to the better pairwise agreement, then to the higher threshold (further from wrong merges).
"""

import asyncio
import re
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from sqlalchemy import select

from app.core.config import get_settings
from app.db.engine import create_engine_from_url, make_session_factory
from app.db.models import KnowledgeChunk, QaExtractionStaging
from app.knowledge.embedder import BgeM3Embedder
from app.knowledge.mining import _dot, _question_lines

SEED = Path(__file__).resolve().parent.parent / "data" / "kb" / "history_seed.sql"
THRESHOLDS = [round(0.80 + 0.01 * i, 2) for i in range(16)]
_GROUP_RE = re.compile(r"^-- dedup-group (\S+): ([\d ]+)\| known: (.+)$")


@dataclass
class Group:
    name: str
    conversations: set[int]
    known: list[str]


@dataclass
class Row:
    id: int
    conversation: int
    question: str
    group: str


def parse_groups(path: Path) -> list[Group]:
    groups = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if m := _GROUP_RE.match(line.strip()):
            groups.append(
                Group(m[1], {int(x) for x in m[2].split()}, [f.strip() for f in m[3].split(";") if f.strip()])
            )
    return groups


def chunk_group(section: str, groups: list[Group]) -> str:
    low = section.lower()
    for g in groups:
        if any(fragment.lower() in low for fragment in g.known):
            return g.name
    return f"chunk:{section}"


def replay(rows, row_vecs, ref_labels, ref_vecs, threshold: float) -> list[tuple[str, str]]:
    """Returns (outcome, predicted cluster) per row; outcome is known / merged / new."""
    winners: list[tuple[list[float], str]] = []  # (vector, cluster)
    out = []
    for row, vec in zip(rows, row_vecs):
        sims = [_dot(vec, r) for r in ref_vecs]
        best_ref = max(range(len(sims)), key=sims.__getitem__) if sims else None
        if best_ref is not None and sims[best_ref] >= threshold:
            out.append(("known", ref_labels[best_ref]))
            continue
        best, best_score = None, -1.0
        for w_vec, w_cluster in winners:
            score = _dot(vec, w_vec)
            if score > best_score:
                best, best_score = w_cluster, score
        if best is not None and best_score >= threshold:
            out.append(("merged", best))
            continue
        cluster = f"row:{row.id}"
        winners.append((vec, cluster))
        out.append(("new", cluster))
    return out


async def load(settings, groups: list[Group]):
    by_conv = {c: g.name for g in groups for c in g.conversations}
    engine = create_engine_from_url(settings.database_url)
    try:
        async with make_session_factory(engine)() as session:
            staging = (
                await session.execute(select(QaExtractionStaging).order_by(QaExtractionStaging.id))
            ).scalars().all()
            chunks = (
                await session.execute(
                    select(KnowledgeChunk.section_path, KnowledgeChunk.questions).where(
                        KnowledgeChunk.content_type != "mined"
                    )
                )
            ).all()
    finally:
        await engine.dispose()
    rows = []
    for s in staging:
        conv = int(s.source_ref.split(":")[1]) if s.source_ref and s.source_ref.startswith("conversation:") else 0
        if conv in by_conv:
            rows.append(Row(s.id, conv, _question_lines(s.question)[0], by_conv[conv]))
    refs = [(section or "", line) for section, questions in chunks for line in _question_lines(questions)]
    return rows, refs


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    groups = parse_groups(SEED)
    rows, refs = await load(settings, groups)
    if not rows:
        print("no staging rows from annotated seed conversations; run `make kb-mine` first")
        return 1
    annotated = {c for g in groups for c in g.conversations}
    print(f"groups: {len(groups)} ({len(annotated)} conversations); staging rows from them: {len(rows)}; "
          f"reference question lines: {len(refs)}; current KB_DEDUP_THRESHOLD: {settings.kb_dedup_threshold:.2f}")
    missing = sorted(annotated - {r.conversation for r in rows})
    if missing:
        print(f"annotated conversations without a staging row (mining extracted nothing): {missing}")

    embedder = BgeM3Embedder(settings.embedding_model_dir, settings.embedding_device, settings.hf_home)
    vecs = embedder.encode([r.question for r in rows] + [line for _, line in refs])
    row_vecs, ref_vecs = vecs[: len(rows)], vecs[len(rows) :]
    ref_labels = [chunk_group(section, groups) for section, _ in refs]

    # Diagnostics: where each row's similarities sit, independent of the threshold.
    print(f"\n{'row':>4} {'group':<23}{'own':>6}{'other':>7}{'peer':>6}{'xrow':>6}  question")
    for i, (row, vec) in enumerate(zip(rows, row_vecs)):
        own = max((_dot(vec, r) for r, lab in zip(ref_vecs, ref_labels) if lab == row.group), default=0.0)
        other = max((_dot(vec, r) for r, lab in zip(ref_vecs, ref_labels) if lab != row.group), default=0.0)
        peer = max((_dot(vec, row_vecs[j]) for j, o in enumerate(rows) if j != i and o.group == row.group),
                   default=0.0)
        xrow = max((_dot(vec, row_vecs[j]) for j, o in enumerate(rows) if o.group != row.group), default=0.0)
        print(f"{row.id:>4} {row.group:<23}{own:>6.3f}{other:>7.3f}{peer:>6.3f}{xrow:>6.3f}  {row.question}")
    print("own = best known chunk of its group, other = best chunk outside it, "
          "peer = best row of its group, xrow = best row of another group")

    group_of = {f"row:{r.id}": r.group for r in rows}  # a winner cluster belongs to its winner's group
    pairs = list(combinations(range(len(rows)), 2))

    def score(out):
        clusters = [cluster for _, cluster in out]
        correct = sum(c == r.group for c, r in zip(clusters, rows))
        wrong = sum(group_of.get(c, c) != r.group for c, r in zip(clusters, rows))
        agree = sum((clusters[a] == clusters[b]) == (rows[a].group == rows[b].group) for a, b in pairs)
        counts = {k: sum(o == k for o, _ in out) for k in ("new", "known", "merged")}
        return counts, correct / len(rows), agree / len(pairs), wrong

    # Against the KB: the real situation (all annotated topics are already known).
    # Empty KB: the same rows with no reference chunks, i.e. how genuinely new knowledge would be merged;
    # here only same-group merges are right, so a wrong merge means two different topics collapsed.
    print(f"\n{'':>5}{'--- against the KB ---':^42}  {'--- empty KB ---':^29}")
    print(f"{'thr':>5}{'kept':>6}{'known':>7}{'merged':>8}{'row acc':>9}{'pairwise':>10}{'wrong':>7}"
          f"  {'kept':>5}{'merged':>8}{'pairwise':>10}{'wrong':>7}")
    results = []
    for t in THRESHOLDS:
        counts, acc, pairwise, wrong = score(replay(rows, row_vecs, ref_labels, ref_vecs, t))
        e_counts, _, e_pairwise, e_wrong = score(replay(rows, row_vecs, [], [], t))
        results.append((t, acc, pairwise, wrong, e_pairwise, e_wrong))
        print(f"{t:>5.2f}{counts['new']:>6}{counts['known']:>7}{counts['merged']:>8}"
              f"{acc:>9.1%}{pairwise:>10.1%}{wrong:>7}"
              f"  {e_counts['new']:>5}{e_counts['merged']:>8}{e_pairwise:>10.1%}{e_wrong:>7}")

    safe = [r for r in results if r[3] == 0 and r[5] == 0]
    if not safe:
        print("\nevery threshold produces a wrong merge")
        return 1
    best = max(safe, key=lambda r: (r[1], r[2], r[4], r[0]))
    print(f"\nrecommended KB_DEDUP_THRESHOLD: {best[0]:.2f} (row accuracy {best[1]:.1%}, pairwise agreement "
          f"{best[2]:.1%}; empty-KB pairwise {best[4]:.1%}; no wrong merges in either replay)")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
