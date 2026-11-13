"""Result summary lines for knowledge-base tasks, shared by the CLI output and the /api/kb `log` field."""

from app.knowledge.ingest import IngestResult
from app.knowledge.mining import DedupeResult, ExtractResult
from app.knowledge.vectorize import KbStatus, VectorizeResult


def status_lines(status: KbStatus) -> list[str]:
    milvus = "unreachable" if status.milvus_count is None else status.milvus_count
    return [
        f"total {status.total}, pending {status.pending}, done {status.done}, "
        f"key clauses {status.key_clauses}, milvus {milvus}, consistent {'yes' if status.consistent else 'no'}"
    ]


def build_lines(result: IngestResult) -> list[str]:
    return [f"build: inserted {result.inserted}, duplicates skipped {result.duplicates}"]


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
