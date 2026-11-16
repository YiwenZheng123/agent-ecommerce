import math

import pytest

from app.knowledge.vector_store import KnowledgeSchemaError, KnowledgeUnavailableError, VectorRow
from tests.knowledge.fakes import FakeEmbedder, FakeVectorStore

ALIASES = {"postage": "delivery", "shipping": "delivery", "charges": "fee"}


def row(i, vec, text="", category="general", content_type=""):
    return VectorRow(i, vec, text, category, content_type)


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_fake_embedder_aliases_make_synonyms_close():
    emb = FakeEmbedder(aliases={"postage": "delivery", "charges": "fee", "shipping": "delivery"})
    postage = emb.encode(["postage"])[0]
    delivery = emb.encode(["delivery charges"])[0]
    payment = emb.encode(["payment methods"])[0]
    assert _cos(postage, delivery) > _cos(postage, payment)


def test_fake_embedder_normalized_and_records_calls():
    emb = FakeEmbedder(dim=32)
    vecs = emb.encode(["Hello world", "another text here"])
    assert len(vecs) == 2 and all(len(v) == 32 for v in vecs)
    for v in vecs:
        assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-9)
    assert emb.calls == [["Hello world", "another text here"]]
    assert emb.encode(["Hello world"])[0] == vecs[0]


def test_fake_store_upsert_idempotent():
    store = FakeVectorStore()
    store.ensure_collection()
    store.upsert([row(1, [1.0, 0.0])])
    store.upsert([row(1, [0.0, 1.0])])
    assert store.count() == 1


def test_fake_store_search_order():
    store = FakeVectorStore()
    store.upsert([row(1, [1.0, 0.0]), row(2, [0.7, 0.7]), row(3, [0.0, 1.0])])
    hits = store.search_dense([1.0, 0.0], limit=2)
    assert [h[0] for h in hits] == [1, 2]
    assert hits[0][1] > hits[1][1]
    store.delete([1])
    assert store.count() == 2


def test_fake_store_fail_raises():
    store = FakeVectorStore()
    store.fail = True
    with pytest.raises(KnowledgeUnavailableError):
        store.count()
    with pytest.raises(KnowledgeUnavailableError):
        store.search_dense([1.0], 1)


def test_fake_store_fail_on_upsert_call():
    store = FakeVectorStore(fail_on_upsert_call=2)
    store.upsert([row(1, [1.0])])
    with pytest.raises(KnowledgeUnavailableError):
        store.upsert([row(2, [1.0])])
    assert store.count() == 1


def _kb_store():
    store = FakeVectorStore()
    store.upsert(
        [
            row(1, [1.0, 0.0], "Mechanical Keyboard K8 works with Macs", "electronics"),
            row(2, [0.0, 1.0], "Returns are accepted within 30 days", "general"),
            row(3, [0.7, 0.7], "Slim jeans keyboards sizing", "apparel"),
        ]
    )
    return store


def test_fake_store_bm25_lowercase_and_plural():
    store = _kb_store()
    hits = store.search_bm25("does the k8 KEYBOARD support mac", 5)
    assert hits[0][0] == 1 and hits[0][1] > hits[1][1]
    assert all(h[1] > 0 for h in hits)
    assert store.search_bm25("zzz", 5) == []


def test_fake_store_expr_filters_by_category():
    store = _kb_store()
    expr = 'product_category in ["apparel", "general"]'
    assert {h[0] for h in store.search_dense([1.0, 0.0], 5, expr=expr)} == {2, 3}
    assert {h[0] for h in store.search_bm25("keyboard", 5, expr=expr)} == {3}
    assert {h[0] for h in store.search_dense([1.0, 0.0], 5, expr='product_category in ["electronics"]')} == {1}


@pytest.mark.parametrize(
    "bad",
    [
        "product_category in ['electronics']",
        'product_category in ["electronics","general"]',
        'product_category == "electronics"',
        "content_type in [\"spec\"]",
    ],
)
def test_fake_store_rejects_unknown_expr_format(bad):
    with pytest.raises(ValueError):
        _kb_store().search_dense([1.0, 0.0], 5, expr=bad)


def test_fake_store_hybrid_rrf_fusion():
    store = _kb_store()
    hits = store.hybrid_search(
        [0.0, 1.0], "keyboard", dense_limit=5, sparse_limit=5, limit=2, rrf_k=60
    )
    assert len(hits) == 2
    ids = [h[0] for h in hits]
    # id 3 is 2nd dense and 2nd bm25... id 1 is 3rd dense/1st bm25; id 2 is 1st dense only.
    dense = [i for i, _ in store.search_dense([0.0, 1.0], 5)]
    bm25 = [i for i, _ in store.search_bm25("keyboard", 5)]
    score = {i: sum(1 / (60 + r + 1) for lst in (dense, bm25) for r, x in enumerate(lst) if x == i) for i in (1, 2, 3)}
    assert ids == sorted(score, key=score.get, reverse=True)[:2]
    assert math.isclose(hits[0][1], score[ids[0]])


def test_fake_store_schema_outdated():
    store = FakeVectorStore(schema_outdated=True)
    with pytest.raises(KnowledgeSchemaError, match="make kb-rebuild"):
        store.ensure_collection()
    with pytest.raises(KnowledgeSchemaError):
        store.search_bm25("x", 1)


def test_fake_store_schema_outdated_count():
    with pytest.raises(KnowledgeSchemaError):
        FakeVectorStore(schema_outdated=True).count()
