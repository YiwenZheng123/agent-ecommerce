"""Spec 13: the knowledge pipeline end to end on the real backends (Docker MySQL, Docker Milvus, BGE-M3 on CUDA).

Isolated from the dev data: chunks live in a throwaway MySQL schema (`throwaway_kb_session_factory`) and vectors
in a temporary Milvus collection that is dropped in `finally`. The `knowledge` collection and the dev
`knowledge_chunks` rows are never touched. Run with `make test-kb-real` or `uv run pytest -m "mysql or milvus or gpu"`.
"""

import uuid

import pytest

from app.core.config import get_settings
from app.knowledge.embedder import BgeM3Embedder
from app.knowledge.ingest import ingest_drafts
from app.knowledge.retriever import KnowledgeRetriever
from app.knowledge.types import ChunkDraft
from app.knowledge.vector_store import MilvusVectorStore
from app.knowledge.vectorize import kb_status, vectorize_pending

pytestmark = [pytest.mark.mysql, pytest.mark.milvus, pytest.mark.gpu]

FACTS = [
    ("delivery", "How much is shipping?", "Standard delivery costs 4.99 USD; orders over 50 USD ship free."),
    ("returns", "Can I return an item?", "You can return unused items within 30 days of delivery."),
    ("payment", "Which payment methods do you accept?", "We accept credit cards, PayPal and gift cards."),
    ("warranty", "How long is the warranty?", "Electronics carry a two-year manufacturer warranty."),
    ("gift cards", "Do gift cards expire?", "Gift cards never expire and can be used on any order."),
    ("membership", "What does membership cost?", "Membership is 29 USD per year and includes early access to sales."),
    ("invoice", "Can I get an invoice?", "An invoice is attached to the shipping confirmation email."),
]
BATCH_SIZE = 2  # FACTS spans several batches


def _drafts() -> list[ChunkDraft]:
    return [
        ChunkDraft(
            category=category,
            questions=question,
            answer=answer,
            section_path=f"Test > {category}",
            content_type="faq",
            is_key_clause=False,
            group_key=f"test#{i}",
        )
        for i, (category, question, answer) in enumerate(FACTS)
    ]


async def test_ingest_vectorize_resume_and_search_on_real_backends(throwaway_kb_session_factory):
    session_factory = throwaway_kb_session_factory
    settings = get_settings()
    embedder = BgeM3Embedder(settings.embedding_model_dir, settings.embedding_device, settings.hf_home)
    collection = f"knowledge_test_{uuid.uuid4().hex[:12]}"
    assert collection != settings.milvus_collection
    store = MilvusVectorStore(settings.milvus_uri, collection, BgeM3Embedder.dim, timeout=30)
    try:
        ingested = await ingest_drafts(session_factory, _drafts())
        assert ingested.inserted == len(FACTS) > BATCH_SIZE

        # Interrupted run: stop after 3 chunks (crosses a batch boundary).
        first = await vectorize_pending(session_factory, embedder, store, batch_size=BATCH_SIZE, limit=3)
        assert (first.processed, first.remaining) == (3, len(FACTS) - 3)
        status = await kb_status(session_factory, store)
        assert (status.pending, status.done, status.milvus_count, status.consistent) == (len(FACTS) - 3, 3, 3, False)

        # Resume: only what is still pending is embedded; a further rerun is a no-op.
        second = await vectorize_pending(session_factory, embedder, store, batch_size=BATCH_SIZE)
        assert (second.processed, second.remaining) == (len(FACTS) - 3, 0)
        third = await vectorize_pending(session_factory, embedder, store, batch_size=BATCH_SIZE)
        assert (third.processed, third.remaining) == (0, 0)

        status = await kb_status(session_factory, store)
        assert status.pending == 0
        assert status.done == store.count() == len(FACTS)
        assert status.consistent

        retriever = KnowledgeRetriever(session_factory, embedder, store, top_k=3, min_score=0.0)
        hits = await retriever.search("How much does shipping cost?", top_k=3, min_score=0.0)
        assert hits, "the search returned nothing"
        assert hits[0].answer == FACTS[0][2]
    finally:
        store.drop()
