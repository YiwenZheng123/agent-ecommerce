import math

import pytest

from app.knowledge.vector_store import KnowledgeUnavailableError
from tests.knowledge.fakes import FakeEmbedder, FakeVectorStore

ALIASES = {"postage": "delivery", "shipping": "delivery", "charges": "fee"}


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
    store.upsert([1], [[1.0, 0.0]])
    store.upsert([1], [[0.0, 1.0]])
    assert store.count() == 1


def test_fake_store_search_order():
    store = FakeVectorStore()
    store.upsert([1, 2, 3], [[1.0, 0.0], [0.7, 0.7], [0.0, 1.0]])
    hits = store.search([1.0, 0.0], limit=2)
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
        store.search([1.0], 1)


def test_fake_store_fail_on_upsert_call():
    store = FakeVectorStore(fail_on_upsert_call=2)
    store.upsert([1], [[1.0]])
    with pytest.raises(KnowledgeUnavailableError):
        store.upsert([2], [[1.0]])
    assert store.count() == 1
