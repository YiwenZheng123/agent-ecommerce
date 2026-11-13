"""Unit checks of the exact pymilvus calls MilvusVectorStore makes (fake client, no Milvus)."""

from unittest.mock import MagicMock

from app.knowledge.vector_store import MilvusVectorStore


class RecordingClient:
    def __init__(self, exists=True):
        self.exists = exists
        self.calls = []

    def __getattr__(self, name):
        def fn(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            if name == "has_collection":
                return self.exists
            if name == "search":
                return [[]]
            if name in {"create_schema", "prepare_index_params"}:
                return MagicMock()
            if name == "query":
                return [{"count(*)": 0}]
            return None

        return fn

    def kw(self, name):
        return [c[2] for c in self.calls if c[0] == name]


def make(client, timeout=7):
    s = MilvusVectorStore("http://x", "c", dim=4, timeout=timeout)
    s._client = client
    return s


def test_search_params_and_strong_consistency():
    c = RecordingClient()
    make(c).search([0.1] * 4, 100)
    kw = c.kw("search")[0]
    assert kw["search_params"] == {"metric_type": "COSINE", "params": {"ef": 100}}
    assert kw["consistency_level"] == "Strong"
    c2 = RecordingClient()
    make(c2).search([0.1] * 4, 5)
    assert c2.kw("search")[0]["search_params"]["params"]["ef"] == 64


def test_ensure_collection_loads_in_both_branches():
    for exists in (True, False):
        c = RecordingClient(exists=exists)
        make(c).ensure_collection()
        assert [n for n, *_ in c.calls].count("load_collection") == 1


def test_timeout_passed_to_every_rpc():
    c = RecordingClient(exists=False)
    s = make(c)
    s.ensure_collection()
    c.exists = True
    s.upsert([1], [[0.0] * 4])
    s.search([0.0] * 4, 3)
    s.delete([1])
    s.count()
    s.drop()
    rpc = [(n, kw) for n, _, kw in c.calls if n not in {"create_schema", "prepare_index_params"}]
    assert rpc
    for name, kw in rpc:
        assert kw.get("timeout") == 7, name


def test_no_timeout_kwarg_when_unset():
    c = RecordingClient()
    make(c, timeout=None).count()
    assert all("timeout" not in kw for _, _, kw in c.calls)
