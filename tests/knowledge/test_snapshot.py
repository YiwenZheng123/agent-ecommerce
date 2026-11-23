from app.knowledge.confidence import Confidence
from app.knowledge.pipeline import Evidence, PipelineResult
from app.knowledge.snapshot import build_snapshot


def _evidence(i: int, answer: str = "a") -> Evidence:
    return Evidence(i, f"s/{i}", f"q{i}", answer, "c", None, "p", 0.5, 0.9 - i / 100)


def _result(items, queries=(), confidence=None) -> PipelineResult:
    return PipelineResult("raw", "std", "bm", "hybrid_rerank", "low_confidence", items, 0.9, queries, confidence)


def test_snapshot_shape_and_truncation():
    items = [_evidence(i, "x" * 500) for i in range(6)]
    conf = Confidence(0.9, 3, 0.1, True, 0.8, 0.3)
    snap = build_snapshot(_result(items, ("e1", "e2"), conf), top_n=5)
    assert snap["query"] == "std" and snap["queries"] == ["e1", "e2"]
    assert snap["confidence"] == conf.to_dict()
    assert [i["rank"] for i in snap["items"]] == [1, 2, 3, 4, 5]
    assert all(len(i["answer"]) == 400 for i in snap["items"])
    assert set(snap["items"][0]) == {
        "rank", "chunk_id", "section_path", "question", "answer", "rerank_score", "retrieval_score"
    }


def test_snapshot_defaults_queries_and_confidence():
    snap = build_snapshot(_result([]), top_n=5)
    assert snap["queries"] == ["std"] and snap["confidence"] is None and snap["items"] == []
