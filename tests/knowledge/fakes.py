"""Deterministic in-memory test doubles for the Embedder and VectorStore protocols."""

import hashlib
import math
import re

from app.knowledge.vector_store import KnowledgeUnavailableError


class FakeEmbedder:
    def __init__(self, dim: int = 64, aliases: dict[str, str] | None = None) -> None:
        self.dim = dim
        self.aliases = aliases or {}
        self.calls: list[list[str]] = []

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9']+", text.lower()):
            root = self.aliases.get(word, word)
            idx = int.from_bytes(hashlib.md5(root.encode()).digest()[:4], "big") % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec] if norm else vec

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._encode_one(t) for t in texts]


class FakeVectorStore:
    def __init__(self, fail_on_upsert_call: int | None = None) -> None:
        self.fail = False
        self.fail_on_upsert_call = fail_on_upsert_call
        self.upsert_calls = 0
        self.vectors: dict[int, list[float]] = {}

    def _check(self) -> None:
        if self.fail:
            raise KnowledgeUnavailableError("fake store is down")

    def ensure_collection(self) -> None:
        self._check()

    def upsert(self, ids: list[int], vectors: list[list[float]]) -> None:
        self._check()
        self.upsert_calls += 1
        if self.fail_on_upsert_call is not None and self.upsert_calls == self.fail_on_upsert_call:
            raise KnowledgeUnavailableError("fake store upsert failure")
        for i, v in zip(ids, vectors, strict=True):
            self.vectors[i] = list(v)

    def search(self, vector: list[float], limit: int) -> list[tuple[int, float]]:
        self._check()
        qn = math.sqrt(sum(x * x for x in vector)) or 1.0
        scored = []
        for i, v in self.vectors.items():
            vn = math.sqrt(sum(x * x for x in v)) or 1.0
            scored.append((i, sum(a * b for a, b in zip(vector, v)) / (qn * vn)))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:limit]

    def delete(self, ids: list[int]) -> None:
        self._check()
        for i in ids:
            self.vectors.pop(i, None)

    def count(self) -> int:
        self._check()
        return len(self.vectors)

    def drop(self) -> None:
        self._check()
        self.vectors.clear()
