"""/api/kb endpoints and the /kb admin page, over a KnowledgeService wired to fakes."""

from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_knowledge_service
from app.core.config import Settings
from app.knowledge.ingest import IngestResult
from app.knowledge.service import KnowledgeService
from app.knowledge.summary import build_lines, vectorize_lines
from app.knowledge.vectorize import VectorizeResult
from tests.api.conftest import _clear_caches
from tests.knowledge.fakes import POSTAGE_ALIASES, FakeEmbedder, FakeVectorStore

FAQ = """<!-- content_type: faq -->
# FAQ

## Delivery

### How much is shipping? | What is the delivery fee?

Standard delivery costs 4.99 USD.

### Do you ship abroad?

We ship to the EU and the UK.
"""

MANUAL_TEXT = """# Gift wrapping

We offer gift wrapping for a small fee on every order.

# Shipping

Shipping is free over $50, otherwise $5.99 per order.
"""

BUSY = {"detail": "Another knowledge-base job is running."}
DOWN = {"detail": "Milvus is not reachable."}


@dataclass
class KbEnv:
    client: TestClient
    service: KnowledgeService
    store: FakeVectorStore
    docs: Path


class _HeldLock:
    """Stands in for the service lock while another long task holds it."""

    def locked(self) -> bool:
        return True


@pytest.fixture
def kb(monkeypatch, tmp_path, session_factory):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("KB_PRELOAD", "false")
    _clear_caches()
    from app.main import create_app

    docs = tmp_path / "kb"
    docs.mkdir()
    (docs / "faq.md").write_text(FAQ, encoding="utf-8")
    manual = docs / "manual"
    manual.mkdir()
    (manual / "old.md").write_text("<!-- content_type: manual -->\n# Old\n\nOld manual entry.\n", encoding="utf-8")
    store = FakeVectorStore()
    service = KnowledgeService(
        session_factory,
        FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES),
        store,
        Settings(llm_api_key="sk-test", kb_docs_dir=str(docs), _env_file=None),
        extractor=None,
    )
    app = create_app()
    app.dependency_overrides[get_knowledge_service] = lambda: service
    yield KbEnv(TestClient(app), service, store, docs)
    _clear_caches()


def test_status_shape(kb):
    r = kb.client.get("/api/kb/status")
    assert r.status_code == 200
    body = r.json()
    assert body == {
        "total": 0,
        "pending": 0,
        "done": 0,
        "key_clauses": 0,
        "milvus_count": 0,
        "consistent": True,
        "mining_status": {
            "extracted": 0,
            "kept": 0,
            "discarded": 0,
            "batches": 0,
            "mined_conversations": 0,
            "empty_conversations": 0,
        },
    }


def test_materials_preview_rejects_unknown_path(kb):
    materials = kb.client.get("/api/kb/materials").json()
    assert [m["path"] for m in materials] == ["faq.md"]
    assert materials[0]["content_type"] == "faq"
    assert materials[0]["chunks"] == 2

    ok = kb.client.get("/api/kb/materials/preview", params={"path": "faq.md"})
    assert ok.status_code == 200
    chunks = ok.json()
    assert len(chunks) == 2
    assert chunks[0]["answer"] == "Standard delivery costs 4.99 USD."
    assert {"category", "questions", "section_path", "content_type", "is_key_clause", "is_table"} <= set(chunks[0])

    # Not listed by list_materials (missing, outside the docs dir, or a manual entry) -> 404.
    for path in ("nope.md", "../faq.md", "manual/old.md", "..\\kb\\faq.md"):
        r = kb.client.get("/api/kb/materials/preview", params={"path": path})
        assert r.status_code == 404, path


def test_manual_then_search(kb):
    first = kb.client.post("/api/kb/preview", json={"text": MANUAL_TEXT, "content_type": "manual"})
    assert first.status_code == 200
    assert [c["duplicate"] for c in first.json()] == [False, False]

    added = kb.client.post("/api/kb/manual", json={"text": MANUAL_TEXT, "content_type": "manual", "vectorize": True})
    assert added.status_code == 200
    body = added.json()
    assert body["inserted"] == 2 and body["duplicates"] == 0
    assert body["log"][0] == "manual: inserted 2, duplicates skipped 0"
    assert len(list((kb.docs / "manual").glob("*-manual.md"))) == 1

    again = kb.client.post("/api/kb/preview", json={"text": MANUAL_TEXT, "content_type": "manual"})
    assert [c["duplicate"] for c in again.json()] == [True, True]

    hits = kb.client.post("/api/kb/search", json={"query": "postage", "top_k": 3})
    assert hits.status_code == 200
    assert hits.json()[0]["answer"] == "Shipping is free over $50, otherwise $5.99 per order."
    assert {"id", "score", "section_path", "content_type", "questions", "category"} <= set(hits.json()[0])


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/api/kb/preview", {"text": "# A\n\nB", "content_type": "blog"}),
        ("/api/kb/manual", {"text": "# A\n\nB", "content_type": "blog", "vectorize": False}),
        ("/api/kb/search", {"query": "postage", "top_k": 0}),
        ("/api/kb/search", {"query": "postage", "top_k": 21}),
        ("/api/kb/search", {"query": "", "top_k": 5}),
        ("/api/kb/search", {"query": "x" * 201, "top_k": 5}),
    ],
)
def test_request_validation(kb, path, payload):
    assert kb.client.post(path, json=payload).status_code == 422


def test_vectorize_limit(kb):
    built = kb.client.post("/api/kb/build").json()
    assert built["inserted"] == 3  # faq.md (2) + manual/old.md (1)
    assert built["log"] == build_lines(IngestResult(3, 0, []))

    r = kb.client.post("/api/kb/vectorize", json={"limit": 1})
    assert r.status_code == 200
    assert r.json() == {"processed": 1, "remaining": 2, "log": vectorize_lines(VectorizeResult(1, 2))}
    assert r.json()["log"] == ["vectorize: processed 1, remaining 2"]

    rest = kb.client.post("/api/kb/vectorize", json={"limit": None}).json()
    assert (rest["processed"], rest["remaining"]) == (2, 0)
    assert kb.client.get("/api/kb/status").json()["consistent"] is True


def test_busy_returns_409(kb):
    kb.service._lock = _HeldLock()
    calls = [
        ("/api/kb/build", None),
        ("/api/kb/vectorize", {"limit": None}),
        ("/api/kb/manual", {"text": MANUAL_TEXT, "content_type": "manual", "vectorize": False}),
        ("/api/kb/seed-history", None),
        ("/api/kb/rebuild", {"confirm": "REBUILD"}),
    ]
    for path, payload in calls:
        r = kb.client.post(path, json=payload)
        assert (r.status_code, r.json()) == (409, BUSY), path
    assert kb.client.get("/api/kb/status").status_code == 200  # read-only calls are not blocked


def test_store_down_returns_503(kb):
    kb.client.post("/api/kb/build")
    kb.store.fail = True
    for path, payload in (("/api/kb/vectorize", {"limit": None}), ("/api/kb/search", {"query": "postage", "top_k": 5})):
        r = kb.client.post(path, json=payload)
        assert (r.status_code, r.json()) == (503, DOWN), path
    status = kb.client.get("/api/kb/status").json()
    assert status["milvus_count"] is None and status["consistent"] is False


def test_rebuild_requires_confirm(kb):
    for payload in ({}, {"confirm": "yes"}, {"confirm": "rebuild"}):
        assert kb.client.post("/api/kb/rebuild", json=payload).status_code == 422
    assert kb.client.get("/api/kb/status").json()["total"] == 0  # nothing ran

    r = kb.client.post("/api/kb/rebuild", json={"confirm": "REBUILD"})
    assert r.status_code == 200
    body = r.json()
    assert body["docs_inserted"] == 3 and body["vectorized"] == 3
    assert body["log"] == ["rebuild: docs_inserted 3, mined_inserted 0, vectorized 3, remaining 0"]


def test_staging_and_mining_endpoints(kb):
    assert kb.client.get("/api/kb/staging", params={"limit": 10}).json() == []
    assert kb.client.get("/api/kb/staging", params={"limit": 0}).status_code == 422


def test_kb_page_served(kb):
    r = kb.client.get("/kb")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "Knowledge Base" in r.text
    assert kb.client.get("/").status_code == 200  # the chat page still works
