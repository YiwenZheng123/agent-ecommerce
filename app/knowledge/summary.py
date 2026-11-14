"""Result summary lines for knowledge-base tasks, shared by the CLI output and the /api/kb `log` field."""

from app.knowledge.ingest import IngestResult
from app.knowledge.mining import DedupeResult, ExtractResult
from app.knowledge.vectorize import KbStatus, VectorizeResult


REBUILD_HINT = (
    "Nothing is pending but MySQL done and the Milvus count differ: vectorizing cannot fix this, "
    "run Rebuild everything (`make kb-rebuild`)."
)


def status_lines(status: KbStatus) -> list[str]:
    milvus = "unreachable" if status.milvus_count is None else status.milvus_count
    lines = [
        f"total {status.total}, pending {status.pending}, done {status.done}, "
        f"key clauses {status.key_clauses}, milvus {milvus}, consistent {'yes' if status.consistent else 'no'}"
    ]
    if status.milvus_count is not None and status.pending == 0 and status.done != status.milvus_count:
        lines.append(REBUILD_HINT)
    return lines


def build_lines(result: IngestResult) -> list[str]:
    lines = [f"build: inserted {result.inserted}, duplicates skipped {result.duplicates}"]
    if result.stale:
        lines.append(
            f"{result.stale} chunk(s) no longer match any material — run Rebuild everything to remove them"
        )
    return lines


def manual_lines(result: IngestResult) -> list[str]:
    return [f"manual: inserted {result.inserted}, duplicates skipped {result.duplicates}"]


def vectorize_lines(result: VectorizeResult) -> list[str]:
    return [f"vectorize: processed {result.processed}, remaining {result.remaining}"]


def seed_history_lines(inserted: int) -> list[str]:
    return [f"seed-history: inserted {inserted} conversations"]


def mine_lines(extracted: ExtractResult, deduped: DedupeResult) -> list[str]:
    return [
        f"extract: batches {extracted.batches}, conversations {extracted.conversations}, "
        f"pairs {extracted.pairs}, failed batches {extracted.failed_batches}",
        f"dedupe: kept {deduped.kept}, discarded {deduped.discarded}, inserted {deduped.inserted}",
    ]


def rebuild_lines(summary: dict) -> list[str]:
    return ["rebuild: " + ", ".join(f"{k} {v}" for k, v in summary.items())]
