"""Flywheel candidate prefilter: BGE-M3 cosine ranking of review_queue questions against a new question."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

from app.knowledge.embedder import Embedder


@dataclass(frozen=True)
class Candidate:
    id: int
    question: str
    status: str


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class CandidateFinder:
    def __init__(self, embedder: Embedder, top_k: int) -> None:
        self._embedder = embedder
        self._top_k = top_k
        # question text -> vector; keyed by text so a row whose question was reworded is re-embedded.
        self._cache: dict[str, list[float]] = {}

    def _rank(self, text: str, rows: Sequence[Candidate]) -> list[Candidate]:
        missing = list(dict.fromkeys(r.question for r in rows if r.question not in self._cache))
        texts = [text, *missing]
        vectors = self._embedder.encode(texts)
        query, row_vectors = vectors[0], vectors[1:]
        for question, vec in zip(missing, row_vectors):
            self._cache[question] = vec
        # Embedder vectors are L2-normalised, so the dot product is the cosine similarity.
        scored = [(_dot(query, self._cache[r.question]), r) for r in rows]
        scored.sort(key=lambda t: t[0], reverse=True)
        return [r for _, r in scored[: self._top_k]]

    async def find(self, text: str, rows: Sequence[Candidate]) -> list[Candidate]:
        if not rows:
            return []
        return await asyncio.to_thread(self._rank, text, rows)
