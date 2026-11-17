"""Edge ordering and numbering of retrieved evidence (spec 7.3)."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

from app.knowledge.pipeline import Evidence

T = TypeVar("T")


def edge_order(items: Sequence[T]) -> list[T]:
    """Relevance-descending in, r1, r3, r5, ..., r6, r4, r2 out: strongest at the head, second strongest at the tail."""
    return [*items[0::2], *reversed(items[1::2])]


@dataclass(frozen=True)
class Citation:
    n: int
    chunk_id: int
    section_path: str | None
    question: str
    answer: str

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "chunk_id": self.chunk_id,
            "section_path": self.section_path,
            "question": self.question,
            "answer": self.answer,
        }


def number_evidence(items: list[Evidence], start: int = 1) -> list[Citation]:
    return [
        Citation(n, e.chunk_id, e.section_path, e.question, e.answer)
        for n, e in enumerate(edge_order(items), start=start)
    ]
