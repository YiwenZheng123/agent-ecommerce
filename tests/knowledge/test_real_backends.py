"""Real GPU / real Milvus checks. Excluded from the default run; use `-m "gpu or milvus"`."""

import math
import uuid

import pytest

from app.core.config import get_settings
from app.knowledge.vector_store import KnowledgeUnavailableError, MilvusVectorStore


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


@pytest.mark.gpu
def test_bge_m3_encodes_on_gpu():
    from app.knowledge.embedder import BgeM3Embedder

    s = get_settings()
    emb = BgeM3Embedder(s.embedding_model_dir, s.embedding_device, s.hf_home)
    assert emb.dim == 1024
    q, d, p = emb.encode(
        [
            "shipping fee",
            "Delivery charges depend on the destination and parcel weight.",
            "We accept credit cards and PayPal as payment methods.",
        ]
    )
    assert len(q) == 1024
    assert math.isclose(math.sqrt(_dot(q, q)), 1.0, abs_tol=1e-2)
    assert _dot(q, d) > _dot(q, p)


@pytest.fixture
def milvus_store():
    s = get_settings()
    store = MilvusVectorStore(s.milvus_uri, f"knowledge_test_{uuid.uuid4().hex[:12]}", dim=8, timeout=10)
    try:
        yield store
    finally:
        store.drop()


@pytest.mark.milvus
def test_milvus_roundtrip(milvus_store):
    store = milvus_store
    assert store.count() == 0
    assert store.search([1.0] + [0.0] * 7, 3) == []
    store.ensure_collection()
    store.ensure_collection()  # idempotent
    vecs = [[1.0] + [0.0] * 7, [0.0, 1.0] + [0.0] * 6, [0.0, 0.0, 1.0] + [0.0] * 5]
    store.upsert([11, 22, 33], vecs)
    assert store.count() == 3
    store.upsert([11, 22, 33], vecs)
    assert store.count() == 3
    hits = store.search([0.9, 0.1] + [0.0] * 6, 3)
    assert hits[0][0] == 11
    assert 0 < hits[0][1] <= 1
    store.delete([22])
    assert store.count() == 2


@pytest.mark.milvus
def test_milvus_down_raises_unavailable():
    store = MilvusVectorStore("http://127.0.0.1:1", "knowledge_test_down", dim=8, timeout=3)
    with pytest.raises(KnowledgeUnavailableError):
        store.count()
    with pytest.raises(KnowledgeUnavailableError):
        store.upsert([1], [[0.0] * 8])


@pytest.mark.milvus
def test_milvus_strong_consistency_upsert_then_search(milvus_store):
    store = milvus_store
    store.ensure_collection()
    store.ensure_collection()  # load_collection twice is fine
    store.upsert([101], [[1.0] + [0.0] * 7])
    hits = store.search([1.0] + [0.0] * 7, 5)
    assert [h[0] for h in hits] == [101]
    store.upsert([202], [[0.0, 1.0] + [0.0] * 6])
    assert {h[0] for h in store.search([0.5, 0.5] + [0.0] * 6, 5)} == {101, 202}
