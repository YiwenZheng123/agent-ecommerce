"""Vector store: the VectorStore protocol and the Milvus implementation."""

from dataclasses import dataclass
from typing import Any, Protocol


class KnowledgeUnavailableError(Exception):
    """The vector backend (Milvus) cannot be reached or rejected the call."""


class KnowledgeSchemaError(KnowledgeUnavailableError):
    """The Milvus collection exists but has an outdated schema (no BM25 `sparse` field)."""


class KnowledgeEmptyError(KnowledgeUnavailableError):
    """The Milvus collection is missing or holds no rows: an infrastructure state, not a low-confidence answer."""


@dataclass(frozen=True)
class VectorRow:
    id: int
    vector: list[float]
    text: str
    product_category: str
    content_type: str


class VectorStore(Protocol):
    def ensure_collection(self) -> None: ...
    def upsert(self, rows: list[VectorRow]) -> None: ...
    def search_dense(
        self, vector: list[float], limit: int, expr: str | None = None
    ) -> list[tuple[int, float]]: ...
    def search_bm25(self, text: str, limit: int, expr: str | None = None) -> list[tuple[int, float]]: ...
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
    ) -> list[tuple[int, float]]: ...
    def delete(self, ids: list[int]) -> None: ...
    def count(self) -> int: ...
    def drop(self) -> None: ...


_BM25_SEARCH_PARAMS = {"metric_type": "BM25", "params": {"drop_ratio_search": 0.0}}


def _dense_params(limit: int) -> dict[str, Any]:
    return {"metric_type": "COSINE", "params": {"ef": max(64, limit)}}


class MilvusVectorStore:
    def __init__(self, uri: str, collection: str, dim: int, timeout: float | None = None) -> None:
        self._uri = uri
        self._collection = collection
        self._dim = dim
        self._timeout = timeout
        self._client: Any = None
        self._schema_ok = False

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from pymilvus import MilvusClient

                kwargs: dict[str, Any] = {"uri": self._uri}
                if self._timeout is not None:
                    kwargs["timeout"] = self._timeout
                self._client = MilvusClient(**kwargs)
            except Exception as exc:
                raise KnowledgeUnavailableError(f"Milvus unavailable: {exc}") from exc
        return self._client

    def _t(self) -> dict[str, Any]:
        return {"timeout": self._timeout} if self._timeout is not None else {}

    def _call(self, fn):
        try:
            return fn(self._get_client())
        except KnowledgeUnavailableError:
            raise
        except Exception as exc:
            raise KnowledgeUnavailableError(f"Milvus call failed: {exc}") from exc

    def _check_schema(self, client) -> None:
        """Raise KnowledgeSchemaError for a ch03-era collection (no BM25 `sparse` field); cached once OK."""
        if self._schema_ok:
            return
        info = client.describe_collection(self._collection, **self._t())
        if "sparse" not in {f["name"] for f in info.get("fields", [])}:
            raise KnowledgeSchemaError(
                f"Milvus collection '{self._collection}' has an outdated schema (no BM25 'sparse' field); "
                "run `make kb-rebuild` to recreate it."
            )
        self._schema_ok = True

    def ensure_collection(self) -> None:
        def run(client):
            from pymilvus import DataType, Function, FunctionType

            t = self._t()
            if client.has_collection(self._collection, **t):
                self._check_schema(client)
                client.load_collection(self._collection, **t)
                return
            schema = client.create_schema()
            schema.add_field("id", DataType.INT64, is_primary=True)
            schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self._dim)
            schema.add_field(
                "text",
                DataType.VARCHAR,
                max_length=8192,
                enable_analyzer=True,
                analyzer_params={"type": "english"},
            )
            schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
            schema.add_field("product_category", DataType.VARCHAR, max_length=32)
            schema.add_field("content_type", DataType.VARCHAR, max_length=32)
            schema.add_function(
                Function(
                    name="text_bm25",
                    function_type=FunctionType.BM25,
                    input_field_names=["text"],
                    output_field_names=["sparse"],
                )
            )
            index_params = client.prepare_index_params()
            index_params.add_index(
                field_name="vector",
                index_type="HNSW",
                metric_type="COSINE",
                params={"M": 16, "efConstruction": 200},
            )
            index_params.add_index(
                field_name="sparse",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="BM25",
                params={"bm25_k1": 1.2, "bm25_b": 0.75},
            )
            client.create_collection(self._collection, schema=schema, index_params=index_params, **t)
            client.load_collection(self._collection, **t)
            self._schema_ok = True

        self._call(run)

    def upsert(self, rows: list[VectorRow]) -> None:
        if not rows:
            return
        # `sparse` is not sent: the BM25 function generates it from `text` inside Milvus.
        data = [
            {
                "id": r.id,
                "vector": r.vector,
                "text": r.text,
                "product_category": r.product_category,
                "content_type": r.content_type,
            }
            for r in rows
        ]

        def run(client):
            # No flush per batch: Milvus rate-limits flush (0.1/s by default), so the second batch of a
            # vectorize run was rejected. count() and search() read with Strong consistency, which already
            # sees unflushed (growing-segment) rows; Milvus seals segments on its own.
            client.upsert(self._collection, data=data, **self._t())

        self._call(run)

    def _search(self, data: list, anns_field: str, params: dict, limit: int, expr: str | None):
        def run(client):
            if not client.has_collection(self._collection, **self._t()):
                return []
            self._check_schema(client)
            extra: dict[str, Any] = {"filter": expr} if expr else {}
            res = client.search(
                self._collection,
                data=data,
                anns_field=anns_field,
                limit=limit,
                search_params=params,
                consistency_level="Strong",
                **extra,
                **self._t(),
            )
            return [(int(h["id"]), float(h["distance"])) for h in res[0]]

        return self._call(run)

    def search_dense(
        self, vector: list[float], limit: int, expr: str | None = None
    ) -> list[tuple[int, float]]:
        return self._search([vector], "vector", _dense_params(limit), limit, expr)

    def search_bm25(self, text: str, limit: int, expr: str | None = None) -> list[tuple[int, float]]:
        return self._search([text], "sparse", _BM25_SEARCH_PARAMS, limit, expr)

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
        def run(client):
            from pymilvus import AnnSearchRequest, RRFRanker

            if not client.has_collection(self._collection, **self._t()):
                return []
            self._check_schema(client)
            reqs = [
                AnnSearchRequest(
                    [vector], "vector", _dense_params(dense_limit), limit=dense_limit, expr=expr
                ),
                AnnSearchRequest(
                    [text], "sparse", _BM25_SEARCH_PARAMS, limit=sparse_limit, expr=expr
                ),
            ]
            res = client.hybrid_search(
                self._collection,
                reqs=reqs,
                ranker=RRFRanker(rrf_k),
                limit=limit,
                consistency_level="Strong",
                **self._t(),
            )
            return [(int(h["id"]), float(h["distance"])) for h in res[0]]

        return self._call(run)

    def delete(self, ids: list[int]) -> None:
        if not ids:
            return

        def run(client):
            if client.has_collection(self._collection, **self._t()):
                client.delete(self._collection, ids=ids, **self._t())

        self._call(run)

    def count(self) -> int:
        def run(client):
            if not client.has_collection(self._collection, **self._t()):
                return 0
            self._check_schema(client)
            # get_collection_stats()["row_count"] still counts upsert-superseded and deleted rows until
            # compaction, so ask for a live count with strong consistency instead.
            rows = client.query(
                self._collection, filter="", output_fields=["count(*)"],
                consistency_level="Strong", **self._t(),
            )
            return int(rows[0]["count(*)"])

        return self._call(run)

    def drop(self) -> None:
        def run(client):
            if client.has_collection(self._collection, **self._t()):
                client.drop_collection(self._collection, **self._t())
            self._schema_ok = False

        self._call(run)
