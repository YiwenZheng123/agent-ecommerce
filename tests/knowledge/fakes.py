"""Deterministic in-memory test doubles for the Embedder and VectorStore protocols."""

import hashlib
import math
import re

from app.knowledge.reranker import RerankerUnavailableError
from app.knowledge.vector_store import KnowledgeSchemaError, KnowledgeUnavailableError, VectorRow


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


class FakeReranker:
    """Score = fraction of the query's (lowercased) words that appear in the passage."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, passages: list[str]) -> list[float]:
        if self.fail:
            raise RerankerUnavailableError("fake reranker is down")
        self.calls.append((query, list(passages)))
        words = set(re.findall(r"[a-z0-9']+", query.lower()))
        if not words:
            return [0.0 for _ in passages]
        return [len(words & set(re.findall(r"[a-z0-9']+", p.lower()))) / len(words) for p in passages]


_EXPR_RE = re.compile(r'^product_category in \[("[a-z]+"(?:, "[a-z]+")*)\]$')


def _tokens(text: str) -> set[str]:
    return {w[:-1] if w.endswith("s") and len(w) > 1 else w for w in re.findall(r"[a-z0-9]+", text.lower())}


class FakeVectorStore:
    """In-memory VectorStore. `vectors` is the id -> vector map, `rows` the full VectorRow per id."""

    def __init__(self, fail_on_upsert_call: int | None = None, schema_outdated: bool = False) -> None:
        self.fail = False
        self.schema_outdated = schema_outdated
        self.fail_on_upsert_call = fail_on_upsert_call
        self.upsert_calls = 0
        self.vectors: dict[int, list[float]] = {}
        self.rows: dict[int, VectorRow] = {}

    def _check(self) -> None:
        if self.fail:
            raise KnowledgeUnavailableError("fake store is down")

    def _check_schema(self) -> None:
        self._check()
        if self.schema_outdated:
            raise KnowledgeSchemaError("fake collection has an outdated schema; run `make kb-rebuild`")

    def _allowed(self, expr: str | None) -> set[int]:
        """Ids passing `expr`. Only the exact format Task 7 generates is accepted."""
        if expr is None:
            return set(self.vectors)
        m = _EXPR_RE.match(expr)
        if not m:
            raise ValueError(f"FakeVectorStore only supports 'product_category in [\"a\", \"b\"]', got: {expr!r}")
        wanted = {c.strip('"') for c in m.group(1).split(", ")}
        return {i for i in self.vectors if i in self.rows and self.rows[i].product_category in wanted}

    def ensure_collection(self) -> None:
        self._check_schema()

    def upsert(self, rows: list[VectorRow]) -> None:
        self._check()
        self.upsert_calls += 1
        if self.fail_on_upsert_call is not None and self.upsert_calls == self.fail_on_upsert_call:
            raise KnowledgeUnavailableError("fake store upsert failure")
        for r in rows:
            self.vectors[r.id] = list(r.vector)
            self.rows[r.id] = r

    def search_dense(
        self, vector: list[float], limit: int, expr: str | None = None
    ) -> list[tuple[int, float]]:
        self._check_schema()
        allowed = self._allowed(expr)
        qn = math.sqrt(sum(x * x for x in vector)) or 1.0
        scored = []
        for i, v in self.vectors.items():
            if i not in allowed:
                continue
            vn = math.sqrt(sum(x * x for x in v)) or 1.0
            scored.append((i, sum(a * b for a, b in zip(vector, v)) / (qn * vn)))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:limit]

    def search_bm25(self, text: str, limit: int, expr: str | None = None) -> list[tuple[int, float]]:
        """Token-overlap count over lowercased, trailing-s-stripped words (enough to tell hits apart)."""
        self._check_schema()
        allowed = self._allowed(expr)
        query = _tokens(text)
        scored = []
        for i in self.vectors:
            if i not in allowed or i not in self.rows:
                continue
            overlap = len(query & _tokens(self.rows[i].text))
            if overlap:
                scored.append((i, float(overlap)))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:limit]

    def hybrid_search(
        self,
        vector: list[float],
        text: str,
        *,
        dense_limit: int,
        sparse_limit: int,
        limit: int,
        rrf_k: int,
        expr: str | None = None,
    ) -> list[tuple[int, float]]:
        dense = self.search_dense(vector, dense_limit, expr)
        sparse = self.search_bm25(text, sparse_limit, expr)
        fused: dict[int, float] = {}
        for ranked in (dense, sparse):
            for rank, (i, _) in enumerate(ranked, start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + rank)
        return sorted(fused.items(), key=lambda t: t[1], reverse=True)[:limit]

    def delete(self, ids: list[int]) -> None:
        self._check()
        for i in ids:
            self.vectors.pop(i, None)
            self.rows.pop(i, None)

    def count(self) -> int:
        self._check_schema()
        return len(self.vectors)

    def drop(self) -> None:
        self._check()
        self.vectors.clear()
        self.rows.clear()


# --- Seeded retriever helpers (tests for KnowledgeRetriever / query_faq) ---

POSTAGE_ALIASES = {"postage": "shipping"}

DELIVERY_DRAFT_QUESTIONS = "How much does shipping cost?\nWhat is the delivery fee?"


def kb_drafts():
    from app.knowledge.types import ChunkDraft

    return [
        ChunkDraft(
            "delivery",
            DELIVERY_DRAFT_QUESTIONS,
            "Shipping is free over $50, otherwise $5.99.",
            "Delivery",
            "text",
            True,
            "faq#0:Delivery",
        ),
        ChunkDraft(
            "returns",
            "What is your return policy?\nCan I send an item back?",
            "Unused items can be returned within 30 days of delivery.",
            "Returns",
            "text",
            True,
            "faq#0:Returns",
        ),
        ChunkDraft(
            "payment",
            "Which payment methods do you accept?",
            "We accept Visa, Mastercard and PayPal.",
            "Payment",
            "text",
            False,
            "faq#0:Payment",
        ),
    ]


def kb_drafts_with_products():
    """kb_drafts() plus an electronics chunk (the "K8" laptop battery one) and an apparel chunk."""
    from app.knowledge.types import ChunkDraft

    return kb_drafts() + [
        ChunkDraft(
            "warranty",
            "How long is the warranty on laptops?\nWhat does the laptop battery warranty cover?",
            "Laptops carry a one year warranty; the battery is covered for six months.",
            "Warranty > Electronics",
            "text",
            True,
            "faq#0:Electronics",
            "electronics",
        ),
        ChunkDraft(
            "exchanges",
            "How do I exchange a jacket for another size?",
            "Apparel can be exchanged for another size within 30 days if unworn.",
            "Exchanges > Apparel",
            "text",
            False,
            "faq#0:Apparel",
            "apparel",
        ),
    ]


async def seed_kb(session_factory, embedder, store, drafts=None):
    """Ingest kb_drafts() (or `drafts`) and vectorize them (all rows end up `done`)."""
    from app.knowledge.ingest import ingest_drafts
    from app.knowledge.vectorize import vectorize_pending

    result = await ingest_drafts(session_factory, kb_drafts() if drafts is None else drafts)
    await vectorize_pending(session_factory, embedder, store)
    return result.chunk_ids


def make_fake_retriever(session_factory, *, embedder=None, store=None, top_k=5, min_score=0.2):
    from app.knowledge.retriever import KnowledgeRetriever

    return KnowledgeRetriever(
        session_factory,
        embedder or FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES),
        store or FakeVectorStore(),
        top_k=top_k,
        min_score=min_score,
    )


def make_fake_pipeline(
    session_factory,
    *,
    embedder=None,
    store=None,
    reranker=None,
    rewriter=None,
    synonyms=None,
    dense_top_k=50,
    sparse_top_k=50,
    rrf_k=60,
    fusion_top_k=50,
    rerank_top_k=10,
    min_rerank_score=0.0,
    policy=None,
):
    from app.knowledge.pipeline import RetrievalPipeline
    from app.knowledge.query import Synonyms

    async def identity(question: str) -> str:
        return question

    return RetrievalPipeline(
        session_factory,
        embedder or FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES),
        store or FakeVectorStore(),
        reranker or FakeReranker(),
        rewriter or identity,
        synonyms or Synonyms([]),
        dense_top_k=dense_top_k,
        sparse_top_k=sparse_top_k,
        rrf_k=rrf_k,
        fusion_top_k=fusion_top_k,
        rerank_top_k=rerank_top_k,
        min_rerank_score=min_rerank_score,
        policy=policy,
    )
