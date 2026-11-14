from app.knowledge.ingest import IngestResult
from app.knowledge.summary import REBUILD_HINT, build_lines, status_lines
from app.knowledge.vectorize import KbStatus


def test_build_lines_report_stale_chunks():
    assert build_lines(IngestResult(2, 3, [1, 2])) == ["build: inserted 2, duplicates skipped 3"]
    assert build_lines(IngestResult(0, 5, [], stale=2)) == [
        "build: inserted 0, duplicates skipped 5",
        "2 chunk(s) no longer match any material — run Rebuild everything to remove them",
    ]


def test_status_lines_suggest_rebuild_only_when_done_and_milvus_drift():
    consistent = KbStatus(total=5, pending=0, done=5, key_clauses=1, milvus_count=5, consistent=True)
    assert len(status_lines(consistent)) == 1
    pending = KbStatus(total=5, pending=2, done=3, key_clauses=1, milvus_count=3, consistent=False)
    assert len(status_lines(pending)) == 1  # Vectorize pending fixes this one
    down = KbStatus(total=5, pending=0, done=5, key_clauses=1, milvus_count=None, consistent=False)
    assert len(status_lines(down)) == 1
    drift = KbStatus(total=5, pending=0, done=5, key_clauses=1, milvus_count=3, consistent=False)
    assert status_lines(drift)[1:] == [REBUILD_HINT]
    assert "Rebuild everything" in REBUILD_HINT
