"""Vector store: the VectorStore protocol and the Milvus implementation."""

from typing import Any, Protocol


class KnowledgeUnavailableError(Exception):
    """The vector backend (Milvus) cannot be reached or rejected the call."""


class VectorStore(Protocol):
    def ensure_collection(self) -> None: ...
    def upsert(self, ids: list[int], vectors: list[list[float]]) -> None: ...
    def search(self, vector: list[float], limit: int) -> list[tuple[int, float]]: ...
    def delete(self, ids: list[int]) -> None: ...
    def count(self) -> int: ...
    def drop(self) -> None: ...


class MilvusVectorStore:
    def __init__(self, uri: str, collection: str, dim: int, timeout: float | None = None) -> None:
        self._uri = uri
        self._collection = collection
        self._dim = dim
        self._timeout = timeout
        self._client: Any = None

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

    def _call(self, fn):
        try:
            return fn(self._get_client())
        except KnowledgeUnavailableError:
            raise
        except Exception as exc:
            raise KnowledgeUnavailableError(f"Milvus call failed: {exc}") from exc

    def ensure_collection(self) -> None:
        def run(client):
            from pymilvus import DataType

            if client.has_collection(self._collection):
                return
            schema = client.create_schema()
            schema.add_field("id", DataType.INT64, is_primary=True)
            schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self._dim)
            index_params = client.prepare_index_params()
            index_params.add_index(
                field_name="vector",
                index_type="HNSW",
                metric_type="COSINE",
                params={"M": 16, "efConstruction": 200},
            )
            client.create_collection(self._collection, schema=schema, index_params=index_params)

        self._call(run)

    def upsert(self, ids: list[int], vectors: list[list[float]]) -> None:
        if not ids:
            return
        data = [{"id": i, "vector": v} for i, v in zip(ids, vectors, strict=True)]

        def run(client):
            client.upsert(self._collection, data=data)
            client.flush(self._collection)

        self._call(run)

    def search(self, vector: list[float], limit: int) -> list[tuple[int, float]]:
        def run(client):
            if not client.has_collection(self._collection):
                return []
            res = client.search(
                self._collection,
                data=[vector],
                limit=limit,
                search_params={"metric_type": "COSINE", "params": {"ef": 64}},
            )
            return [(int(h["id"]), float(h["distance"])) for h in res[0]]

        return self._call(run)

    def delete(self, ids: list[int]) -> None:
        if not ids:
            return

        def run(client):
            if client.has_collection(self._collection):
                client.delete(self._collection, ids=ids)

        self._call(run)

    def count(self) -> int:
        def run(client):
            if not client.has_collection(self._collection):
                return 0
            # get_collection_stats()["row_count"] still counts upsert-superseded and deleted rows until
            # compaction, so ask for a live count with strong consistency instead.
            rows = client.query(
                self._collection, filter="", output_fields=["count(*)"], consistency_level="Strong"
            )
            return int(rows[0]["count(*)"])

        return self._call(run)

    def drop(self) -> None:
        def run(client):
            if client.has_collection(self._collection):
                client.drop_collection(self._collection)

        self._call(run)
