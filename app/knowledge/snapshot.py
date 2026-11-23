"""Retrieval snapshot: what one turn retrieved, stored with a pooled low-confidence question for review."""

from app.knowledge.pipeline import PipelineResult

ANSWER_CHARS = 400


def build_snapshot(result: PipelineResult, top_n: int, answer_chars: int = ANSWER_CHARS) -> dict:
    return {
        "query": result.standard_question,
        "queries": list(result.queries) or [result.standard_question],
        "confidence": result.confidence.to_dict() if result.confidence is not None else None,
        "items": [
            {
                "rank": rank,
                "chunk_id": item.chunk_id,
                "section_path": item.section_path,
                "question": item.question,
                "answer": item.answer[:answer_chars],
                "rerank_score": item.rerank_score,
                "retrieval_score": item.retrieval_score,
            }
            for rank, item in enumerate(result.items[:top_n], start=1)
        ],
    }
