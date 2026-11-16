"""Real GPU / real Milvus checks. Excluded from the default run; use `-m "gpu or milvus"`."""

import math
import uuid

import pytest

from app.core.config import get_settings
from app.knowledge.vector_store import KnowledgeSchemaError, KnowledgeUnavailableError, MilvusVectorStore, VectorRow


def vrow(i, vec, text="", category="general", content_type=""):
    return VectorRow(i, vec, text or f"row {i}", category, content_type)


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
    assert store.search_dense([1.0] + [0.0] * 7, 3) == []
    store.ensure_collection()
    store.ensure_collection()  # idempotent
    vecs = [[1.0] + [0.0] * 7, [0.0, 1.0] + [0.0] * 6, [0.0, 0.0, 1.0] + [0.0] * 5]
    store.upsert([vrow(i, v) for i, v in zip([11, 22, 33], vecs)])
    assert store.count() == 3
    store.upsert([vrow(i, v) for i, v in zip([11, 22, 33], vecs)])
    assert store.count() == 3
    hits = store.search_dense([0.9, 0.1] + [0.0] * 6, 3)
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
        store.upsert([vrow(1, [0.0] * 8)])


@pytest.mark.milvus
def test_milvus_strong_consistency_upsert_then_search(milvus_store):
    store = milvus_store
    store.ensure_collection()
    store.ensure_collection()  # load_collection twice is fine
    store.upsert([vrow(101, [1.0] + [0.0] * 7)])
    hits = store.search_dense([1.0] + [0.0] * 7, 5)
    assert [h[0] for h in hits] == [101]
    store.upsert([vrow(202, [0.0, 1.0] + [0.0] * 6)])
    assert {h[0] for h in store.search_dense([0.5, 0.5] + [0.0] * 6, 5)} == {101, 202}


QUESTION = "does the k8 keyboard support mac"


def _seed_k8(store):
    store.ensure_collection()
    store.upsert(
        [
            vrow(1, [1.0] + [0.0] * 7, "specs\nDoes it work with Mac?\nThe Mechanical Keyboard K8 supports Mac.", "electronics", "spec"),
            vrow(2, [0.0, 1.0] + [0.0] * 6, "returns\nCan I return an item?\nReturns are accepted within 30 days.", "general", "text"),
            vrow(3, [0.0, 0.0, 1.0] + [0.0] * 5, "sizing\nHow do jeans fit?\nSlim fit jeans run true to size.", "apparel", "spec"),
        ]
    )


@pytest.mark.milvus
def test_bm25_lowercase_matches_model_token(milvus_store):
    _seed_k8(milvus_store)
    hits = milvus_store.search_bm25(QUESTION, 5)
    assert hits and hits[0][0] == 1
    assert 2 not in {h[0] for h in hits}


@pytest.mark.milvus
def test_category_filter(milvus_store):
    _seed_k8(milvus_store)
    assert 1 in {h[0] for h in milvus_store.search_bm25(QUESTION, 5)}
    expr = 'product_category in ["apparel", "general"]'
    assert 1 not in {h[0] for h in milvus_store.search_bm25(QUESTION, 5, expr=expr)}
    assert 1 not in {h[0] for h in milvus_store.search_dense([1.0] + [0.0] * 7, 5, expr=expr)}
    assert {h[0] for h in milvus_store.search_dense([1.0] + [0.0] * 7, 5, expr=expr)} == {2, 3}


@pytest.mark.milvus
def test_hybrid_returns_fused(milvus_store):
    _seed_k8(milvus_store)
    # Dense favours row 2, BM25 favours row 1: both must appear in the fused list, row 3 only via dense.
    hits = milvus_store.hybrid_search(
        [0.0, 1.0] + [0.0] * 6, QUESTION, dense_limit=5, sparse_limit=5, limit=5, rrf_k=60
    )
    ids = [h[0] for h in hits]
    assert {1, 2} <= set(ids)
    assert all(h[1] > 0 for h in hits)
    filtered = milvus_store.hybrid_search(
        [0.0, 1.0] + [0.0] * 6, QUESTION, dense_limit=5, sparse_limit=5, limit=5, rrf_k=60,
        expr='product_category in ["apparel", "general"]',
    )
    assert 1 not in {h[0] for h in filtered}


@pytest.mark.milvus
def test_outdated_ch03_collection_raises_schema_error_and_is_kept(milvus_store):
    from pymilvus import DataType, MilvusClient

    s = get_settings()
    client = MilvusClient(uri=s.milvus_uri)
    schema = client.create_schema()
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=8)
    idx = client.prepare_index_params()
    idx.add_index(field_name="vector", index_type="HNSW", metric_type="COSINE", params={"M": 16, "efConstruction": 200})
    client.create_collection(milvus_store._collection, schema=schema, index_params=idx)
    with pytest.raises(KnowledgeSchemaError, match="make kb-rebuild"):
        milvus_store.ensure_collection()
    with pytest.raises(KnowledgeSchemaError):
        milvus_store.search_bm25("x", 3)
    with pytest.raises(KnowledgeSchemaError):
        milvus_store.count()
    assert client.has_collection(milvus_store._collection)  # never auto-dropped


@pytest.mark.gpu
def test_bge_reranker_real_scores():
    from app.knowledge.reranker import BgeReranker

    s = get_settings()
    reranker = BgeReranker(s.reranker_model_dir, s.embedding_device, s.hf_home)
    delivery, payment = reranker.score(
        "how much is the postage",
        [
            "Delivery charges depend on the destination and parcel weight.",
            "We accept credit cards and PayPal as payment methods.",
        ],
    )
    assert 0.0 <= payment <= 1.0
    assert 0.0 <= delivery <= 1.0
    assert delivery > payment
    assert len(reranker.score("how much is the postage", ["Delivery is free over $50."])) == 1
