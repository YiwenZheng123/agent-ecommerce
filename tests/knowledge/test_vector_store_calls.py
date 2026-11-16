"""Unit checks of the exact pymilvus calls MilvusVectorStore makes (fake client, no Milvus)."""

import pytest

from app.knowledge.vector_store import KnowledgeSchemaError, MilvusVectorStore, VectorRow


class RecSchema:
    def __init__(self):
        self.fields = []
        self.functions = []

    def add_field(self, name, dtype, **kwargs):
        self.fields.append((name, dtype, kwargs))

    def add_function(self, fn):
        self.functions.append(fn)


class RecIndexParams:
    def __init__(self):
        self.indexes = []

    def add_index(self, **kwargs):
        self.indexes.append(kwargs)


class RecordingClient:
    def __init__(self, exists=True, has_sparse=True):
        self.exists = exists
        self.has_sparse = has_sparse
        self.calls = []
        self.schema = RecSchema()
        self.index_params = RecIndexParams()

    def __getattr__(self, name):
        def fn(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            if name == "has_collection":
                return self.exists
            if name == "search":
                return [[]]
            if name == "create_schema":
                return self.schema
            if name == "prepare_index_params":
                return self.index_params
            if name == "describe_collection":
                names = ["id", "vector", "text", "product_category", "content_type"]
                if self.has_sparse:
                    names.append("sparse")
                return {"fields": [{"name": n} for n in names]}
            if name == "hybrid_search":
                return [[]]
            if name == "query":
                return [{"count(*)": 0}]
            return None

        return fn

    def kw(self, name):
        return [c[2] for c in self.calls if c[0] == name]


ROW = VectorRow(id=1, vector=[0.0] * 4, text="Mechanical Keyboard K8", product_category="electronics", content_type="spec")


def make(client, timeout=7):
    s = MilvusVectorStore("http://x", "c", dim=4, timeout=timeout)
    s._client = client
    return s


def test_search_params_and_strong_consistency():
    c = RecordingClient()
    make(c).search_dense([0.1] * 4, 100)
    kw = c.kw("search")[0]
    assert kw["search_params"] == {"metric_type": "COSINE", "params": {"ef": 100}}
    assert kw["consistency_level"] == "Strong"
    c2 = RecordingClient()
    make(c2).search_dense([0.1] * 4, 5)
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
    s.upsert([ROW])
    s.search_dense([0.0] * 4, 3)
    s.search_bm25("k8", 3)
    s.hybrid_search([0.0] * 4, "k8", dense_limit=5, sparse_limit=5, limit=5, rrf_k=60)
    s.delete([1])
    s.count()
    s.drop()
    rpc = [(n, kw) for n, _, kw in c.calls if n not in {"create_schema", "prepare_index_params"}]
    assert {"hybrid_search", "search"} <= {n for n, _ in rpc}
    for name, kw in rpc:
        assert kw.get("timeout") == 7, name


def test_no_timeout_kwarg_when_unset():
    c = RecordingClient()
    make(c, timeout=None).count()
    assert all("timeout" not in kw for _, _, kw in c.calls)


def test_ensure_collection_schema():
    c = RecordingClient(exists=False)
    make(c).ensure_collection()
    fields = {f[0]: f for f in c.schema.fields}
    assert set(fields) == {"id", "vector", "text", "sparse", "product_category", "content_type"}
    assert len(c.schema.fields) == 6
    assert fields["text"][2] == {"max_length": 8192, "enable_analyzer": True, "analyzer_params": {"type": "english"}}
    assert fields["product_category"][2]["max_length"] == 32
    assert fields["content_type"][2]["max_length"] == 32
    assert len(c.schema.functions) == 1
    fn = c.schema.functions[0]
    assert (fn.name, fn.input_field_names, fn.output_field_names) == ("text_bm25", ["text"], ["sparse"])
    assert fn.type.name == "BM25"
    by_field = {i["field_name"]: i for i in c.index_params.indexes}
    assert len(c.index_params.indexes) == 2
    assert by_field["vector"]["index_type"] == "HNSW" and by_field["vector"]["metric_type"] == "COSINE"
    assert by_field["sparse"]["index_type"] == "SPARSE_INVERTED_INDEX"
    assert by_field["sparse"]["metric_type"] == "BM25"
    assert by_field["sparse"]["params"] == {"bm25_k1": 1.2, "bm25_b": 0.75}


def test_search_bm25_passes_raw_text():
    c = RecordingClient()
    make(c).search_bm25("does the k8 keyboard support mac", 7, expr='product_category in ["general"]')
    kw = c.kw("search")[0]
    assert kw["data"] == ["does the k8 keyboard support mac"]
    assert kw["anns_field"] == "sparse"
    assert kw["search_params"] == {"metric_type": "BM25", "params": {"drop_ratio_search": 0.0}}
    assert kw["limit"] == 7
    assert kw["filter"] == 'product_category in ["general"]'
    assert kw["consistency_level"] == "Strong"


def test_hybrid_search_requests():
    from pymilvus import RRFRanker

    c = RecordingClient()
    expr = 'product_category in ["electronics", "general"]'
    make(c).hybrid_search(
        [0.1] * 4, "k8 keyboard", dense_limit=50, sparse_limit=50, limit=50, rrf_k=60, expr=expr
    )
    kw = c.kw("hybrid_search")[0]
    dense, sparse = kw["reqs"]
    assert (dense.anns_field, dense.param, dense.limit, dense.data) == (
        "vector", {"metric_type": "COSINE", "params": {"ef": 64}}, 50, [[0.1] * 4],
    )
    assert (sparse.anns_field, sparse.param, sparse.limit, sparse.data) == (
        "sparse", {"metric_type": "BM25", "params": {"drop_ratio_search": 0.0}}, 50, ["k8 keyboard"],
    )
    assert dense.expr == sparse.expr == expr
    assert isinstance(kw["ranker"], RRFRanker)
    assert kw["ranker"].dict()["params"]["k"] == 60
    assert kw["limit"] == 50
    assert kw["consistency_level"] == "Strong"


def test_outdated_collection_raises_schema_error():
    c = RecordingClient(has_sparse=False)
    s = make(c)
    with pytest.raises(KnowledgeSchemaError, match="make kb-rebuild"):
        s.ensure_collection()
    with pytest.raises(KnowledgeSchemaError):
        s.search_dense([0.0] * 4, 3)
    with pytest.raises(KnowledgeSchemaError):
        s.search_bm25("x", 3)
    assert "drop_collection" not in [n for n, *_ in c.calls]
    assert "create_collection" not in [n for n, *_ in c.calls]


def test_schema_check_cached_after_success():
    c = RecordingClient()
    s = make(c)
    s.search_dense([0.0] * 4, 3)
    s.search_bm25("x", 3)
    assert [n for n, *_ in c.calls].count("describe_collection") == 1


def test_upsert_sends_metadata():
    c = RecordingClient()
    make(c).upsert([ROW, VectorRow(2, [0.0] * 4, "t", "general", "")])
    data = c.kw("upsert")[0]["data"]
    assert data[0] == {
        "id": 1, "vector": [0.0] * 4, "text": "Mechanical Keyboard K8",
        "product_category": "electronics", "content_type": "spec",
    }
    assert "sparse" not in data[0]
    assert data[1]["content_type"] == ""


def test_count_checks_schema():
    c = RecordingClient(has_sparse=False)
    with pytest.raises(KnowledgeSchemaError, match="make kb-rebuild"):
        make(c).count()
    assert "query" not in [n for n, *_ in c.calls]
