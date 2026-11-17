"""/api/kb endpoints and the /kb admin page, over a KnowledgeService wired to fakes."""

from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_knowledge_service
from app.core.config import Settings
from app.knowledge.ingest import IngestResult
from app.knowledge.mining import MinedPair, Transcript
from app.knowledge.pipeline import RetrievalPipeline
from app.knowledge.service import KnowledgeService
from app.knowledge.summary import build_lines, vectorize_lines
from app.knowledge.vectorize import VectorizeResult
from tests.api.conftest import _clear_caches
from tests.knowledge.fakes import POSTAGE_ALIASES, FakeEmbedder, FakeVectorStore, make_fake_pipeline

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

VOUCHER_Q = "Can I pay with a voucher code?"
VOUCHER_A = "Yes, enter the voucher at checkout."

# One seed conversation in the format of data/kb/history_seed.sql.
HISTORY_SEED = f"""INSERT INTO conversations (id, user_id, status) VALUES (900001, 'seed-history-01', 'closed');
INSERT INTO messages (conversation_id, role, content) VALUES (900001, 'user', '{VOUCHER_Q}');
INSERT INTO messages (conversation_id, role, content) VALUES (900001, 'assistant', '{VOUCHER_A}');
"""


class VoucherExtractor:
    """Fake LLM extractor: one voucher Q&A pair per conversation."""

    async def __call__(self, transcripts: list[Transcript]) -> list[MinedPair]:
        return [
            MinedPair(
                question=VOUCHER_Q, answer=VOUCHER_A, category="payment", source_conversation_id=t.conversation_id
            )
            for t in transcripts
        ]


BUSY = {"detail": "Another knowledge-base job is running."}
DOWN = {"detail": "Milvus is not reachable."}


@dataclass
class KbEnv:
    client: TestClient
    service: KnowledgeService
    store: FakeVectorStore
    docs: Path
    pipeline: RetrievalPipeline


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
    (docs / "history_seed.sql").write_text(HISTORY_SEED, encoding="utf-8")
    (manual / "old.md").write_text("<!-- content_type: manual -->\n# Old\n\nOld manual entry.\n", encoding="utf-8")
    store = FakeVectorStore()
    embedder = FakeEmbedder(dim=1024, aliases=POSTAGE_ALIASES)
    pipeline = make_fake_pipeline(session_factory, embedder=embedder, store=store)
    service = KnowledgeService(
        session_factory,
        embedder,
        store,
        Settings(llm_api_key="sk-test", kb_docs_dir=str(docs), _env_file=None),
        extractor=VoucherExtractor(),
        pipeline=pipeline,
    )
    app = create_app()
    app.dependency_overrides[get_knowledge_service] = lambda: service
    yield KbEnv(TestClient(app), service, store, docs, pipeline)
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

    hits = kb.client.post("/api/kb/search", json={"query": "postage", "top_k": 3, "strategy": "dense"})
    assert hits.status_code == 200
    body = hits.json()
    assert set(body) == {"standard_question", "bm25_query", "status", "top_score", "items"}
    assert body["standard_question"] == "postage"  # the fake rewriter returns the question unchanged
    assert len(body["items"]) <= 3
    top = body["items"][0]
    assert top["answer"] == "Shipping is free over $50, otherwise $5.99 per order."
    assert set(top) >= {"chunk_id", "section_path", "question", "answer", "product_category", "scores"}
    assert set(top["scores"]) == {"dense", "bm25", "rrf", "rerank"}
    assert top["scores"]["dense"] is not None and top["scores"]["rrf"] is not None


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
        ("/api/kb/manual", {"text": MANUAL_TEXT, "content_type": "manual", "vectorize": True}),
        ("/api/kb/seed-history", None),
        ("/api/kb/mine", None),
        ("/api/kb/rebuild", {"confirm": "REBUILD"}),
    ]
    for path, payload in calls:
        r = kb.client.post(path, json=payload)
        assert (r.status_code, r.json()) == (409, BUSY), path
    assert list((kb.docs / "manual").iterdir()) == [kb.docs / "manual" / "old.md"]  # busy: nothing written
    # Read-only calls are not blocked.
    assert kb.client.get("/api/kb/status").status_code == 200
    assert kb.client.post("/api/kb/preview", json={"text": MANUAL_TEXT, "content_type": "manual"}).status_code == 200
    assert kb.client.get("/api/kb/materials/preview", params={"path": "faq.md"}).status_code == 200


def test_store_down_returns_503(kb):
    kb.client.post("/api/kb/build")
    kb.store.fail = True
    calls = (
        ("/api/kb/vectorize", {"limit": None}),
        ("/api/kb/search", {"query": "postage", "top_k": 5}),
        ("/api/kb/rebuild", {"confirm": "REBUILD"}),
    )
    for path, payload in calls:
        r = kb.client.post(path, json=payload)
        assert (r.status_code, r.json()) == (503, DOWN), path
    status = kb.client.get("/api/kb/status").json()
    assert status["milvus_count"] is None and status["consistent"] is False


def test_manual_with_store_down_keeps_pending_chunks(kb):
    kb.store.fail = True
    r = kb.client.post("/api/kb/manual", json={"text": MANUAL_TEXT, "content_type": "manual", "vectorize": True})
    assert r.status_code == 200
    body = r.json()
    assert (body["inserted"], body["duplicates"], body["vectorized"]) == (2, 0, False)
    assert body["log"] == [
        "manual: inserted 2, duplicates skipped 0",
        "Saved 2 chunk(s) as pending — Milvus is not reachable; run Vectorize pending once it is back.",
    ]
    assert len(list((kb.docs / "manual").glob("*-manual.md"))) == 1  # the entry is kept for rebuilds
    status = kb.client.get("/api/kb/status").json()
    assert (status["total"], status["pending"]) == (2, 2)

    kb.store.fail = False
    done = kb.client.post("/api/kb/vectorize", json={"limit": None}).json()
    assert (done["processed"], done["remaining"]) == (2, 0)


def test_manual_vectorizes_when_asked(kb):
    body = kb.client.post(
        "/api/kb/manual", json={"text": MANUAL_TEXT, "content_type": "manual", "vectorize": True}
    ).json()
    assert body["vectorized"] is True
    assert body["log"] == ["manual: inserted 2, duplicates skipped 0", "vectorize: processed 2, remaining 0"]
    plain = kb.client.post(
        "/api/kb/manual", json={"text": "# Other\n\nAnother entry.", "content_type": "manual", "vectorize": False}
    ).json()
    assert plain["vectorized"] is False and plain["log"] == ["manual: inserted 1, duplicates skipped 0"]


def test_invalid_material_returns_422(kb):
    (kb.docs / "broken.md").write_text("# No type header\n\nSome text.\n", encoding="utf-8")
    r = kb.client.get("/api/kb/materials/preview", params={"path": "broken.md"})
    assert r.status_code == 422
    assert r.json()["detail"] == (
        "Material broken.md is invalid: first line must be '<!-- content_type: <type> -->'"
    )
    listing = kb.client.get("/api/kb/materials")
    assert listing.status_code == 422 and listing.json()["detail"].startswith("Material broken.md is invalid")
    assert kb.client.post("/api/kb/build").status_code == 422

    (kb.docs / "broken.md").write_bytes(b"<!-- content_type: faq -->\n# Bad\n\n\xff\xfe text\n")
    r = kb.client.get("/api/kb/materials/preview", params={"path": "broken.md"})
    assert (r.status_code, r.json()["detail"]) == (422, "Material broken.md is invalid: not valid UTF-8 text")


def test_seed_history_and_mine(kb):
    seeded = kb.client.post("/api/kb/seed-history")
    assert seeded.status_code == 200
    assert seeded.json() == {"inserted": 1, "log": ["seed-history: inserted 1 conversations"]}
    assert kb.client.post("/api/kb/seed-history").json()["inserted"] == 0  # idempotent

    mined = kb.client.post("/api/kb/mine")
    assert mined.status_code == 200
    body = mined.json()
    assert body["log"] == [
        "extract: batches 1, conversations 1, pairs 1, failed batches 0",
        "dedupe: kept 1, discarded 0, inserted 1",
        "vectorize: processed 1, remaining 0",
    ]
    assert body["vectorize"] == {"processed": 1, "remaining": 0}

    status = kb.client.get("/api/kb/status").json()
    assert status["mining_status"] == {
        "extracted": 0,
        "kept": 1,
        "discarded": 0,
        "batches": 1,
        "mined_conversations": 1,
        "empty_conversations": 0,
    }
    assert (status["total"], status["done"], status["consistent"]) == (1, 1, True)
    rows = kb.client.get("/api/kb/staging", params={"limit": 10}).json()
    assert [(r["question"], r["answer"], r["category"], r["status"]) for r in rows] == [
        (VOUCHER_Q, VOUCHER_A, "payment", "kept")
    ]


def test_mine_keeps_log_when_vectorize_fails(kb):
    kb.client.post("/api/kb/seed-history")
    kb.store.fail = True
    r = kb.client.post("/api/kb/mine")
    assert r.status_code == 200
    body = r.json()
    assert body["vectorize"] is None
    assert body["log"] == [
        "extract: batches 1, conversations 1, pairs 1, failed batches 0",
        "dedupe: kept 1, discarded 0, inserted 1",
        "vectorize: skipped — Milvus is not reachable; run Vectorize pending once it is back.",
    ]
    assert kb.client.get("/api/kb/status").json()["pending"] == 1


def test_mine_llm_failure_returns_502(kb, monkeypatch):
    from app.knowledge import mining

    async def boom(*args, **kwargs):
        raise RuntimeError("upstream exploded")

    monkeypatch.setattr(mining, "extract_pending_conversations", boom)
    r = kb.client.post("/api/kb/mine")
    assert (r.status_code, r.json()) == (502, {"detail": "The language model request failed."})


def test_rebuild_requires_confirm(kb):
    for payload in ({}, {"confirm": "yes"}, {"confirm": "rebuild"}):
        assert kb.client.post("/api/kb/rebuild", json=payload).status_code == 422
    assert kb.client.get("/api/kb/status").json()["total"] == 0  # nothing ran

    r = kb.client.post("/api/kb/rebuild", json={"confirm": "REBUILD"})
    assert r.status_code == 200
    body = r.json()
    assert body["docs_inserted"] == 3 and body["vectorized"] == 3
    assert body["log"] == ["rebuild: docs_inserted 3, mined_inserted 0, vectorized 3, remaining 0"]


def test_staging_limit_validation(kb):
    assert kb.client.get("/api/kb/staging", params={"limit": 10}).json() == []
    assert kb.client.get("/api/kb/staging", params={"limit": 0}).status_code == 422


def test_kb_page_served(kb):
    r = kb.client.get("/kb")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "Knowledge Base" in r.text
    assert kb.client.get("/").status_code == 200  # the chat page still works


NO_TABLES = {"detail": "Knowledge tables are missing — run `make kb-init-db`."}


def _missing_table(*_args, **_kwargs):
    from sqlalchemy.exc import ProgrammingError

    raise ProgrammingError("SELECT", {}, Exception("(1146, \"Table 'customer_service.knowledge_chunks' doesn't exist\")"))


def test_missing_tables_return_503(kb, monkeypatch):
    async def missing(*args, **kwargs):
        _missing_table()

    for name in ("status", "build_docs", "vectorize", "search"):
        monkeypatch.setattr(kb.service, name, missing)
    assert (lambda r: (r.status_code, r.json()))(kb.client.get("/api/kb/status")) == (503, NO_TABLES)
    for path, payload in (
        ("/api/kb/build", None),
        ("/api/kb/vectorize", {"limit": None}),
        ("/api/kb/search", {"query": "postage", "top_k": 5}),
    ):
        r = kb.client.post(path, json=payload)
        assert (r.status_code, r.json()) == (503, NO_TABLES), path


def test_build_reports_stale_chunks(kb):
    assert kb.client.post("/api/kb/build").json()["stale"] == 0
    faq = kb.docs / "faq.md"
    faq.write_text(faq.read_text(encoding="utf-8").replace("4.99 USD", "5.49 USD"), encoding="utf-8")
    body = kb.client.post("/api/kb/build").json()
    assert (body["inserted"], body["stale"]) == (1, 1)
    assert body["log"][-1] == "1 chunk(s) no longer match any material — run Rebuild everything to remove them"


def test_kb_page_labels_build_as_additive(kb):
    page = kb.client.get("/kb").text
    assert "Add new chunks" in page
    assert "Rebuild chunks" not in page
    assert "Rebuild everything" in page


def test_outdated_schema_surfaces_rebuild_hint(kb):
    kb.client.post("/api/kb/build")
    kb.store.schema_outdated = True
    for path, payload in (
        ("/api/kb/vectorize", {"limit": None}),
        ("/api/kb/search", {"query": "postage", "top_k": 5}),
    ):
        r = kb.client.post(path, json=payload)
        assert r.status_code == 503, path
        assert "make kb-rebuild" in r.json()["detail"] and r.json() != DOWN, path
    r = kb.client.get("/api/kb/status")
    assert r.status_code == 503 and "make kb-rebuild" in r.json()["detail"]


def test_manual_with_outdated_schema_keeps_pending_with_rebuild_note(kb):
    kb.store.schema_outdated = True
    r = kb.client.post("/api/kb/manual", json={"text": MANUAL_TEXT, "content_type": "manual", "vectorize": True})
    assert r.status_code == 200
    body = r.json()
    assert body["vectorized"] is False
    assert any("make kb-rebuild" in line for line in body["log"])
    assert not any("not reachable" in line for line in body["log"])


def _build_and_vectorize(kb) -> None:
    kb.client.post("/api/kb/build")
    kb.client.post("/api/kb/vectorize", json={"limit": None})


def test_get_chunk_ok(kb):
    _build_and_vectorize(kb)
    items = kb.client.post("/api/kb/search", json={"query": "delivery fee", "strategy": "dense"}).json()["items"]
    chunk_id = next(h["chunk_id"] for h in items if h["answer"] == "Standard delivery costs 4.99 USD.")
    r = kb.client.get(f"/api/kb/chunks/{chunk_id}")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {
        "id", "section_path", "questions", "answer", "content_type", "product_category", "prev_chunk_id", "next_chunk_id"
    }
    assert body["id"] == chunk_id
    assert body["answer"] == "Standard delivery costs 4.99 USD."
    assert body["questions"].splitlines()[0] == "How much is shipping?"
    assert (body["content_type"], body["product_category"]) == ("faq", "general")


def test_get_chunk_404_for_pending_and_missing(kb):
    kb.client.post("/api/kb/build")  # the rows exist but are still pending
    pending_id = kb.client.get("/api/kb/status").json()["total"]  # ids start at 1, so the last one exists
    for chunk_id in (pending_id, 999_999):
        r = kb.client.get(f"/api/kb/chunks/{chunk_id}")
        assert (r.status_code, r.json()) == (404, {"detail": "Chunk not found."}), chunk_id


def test_search_strategy_param(kb, monkeypatch):
    _build_and_vectorize(kb)
    seen: list[dict] = []
    real_run = kb.pipeline.run

    async def spy(question, **kwargs):
        seen.append(kwargs)
        return await real_run(question, **kwargs)

    monkeypatch.setattr(kb.pipeline, "run", spy)
    r = kb.client.post(
        "/api/kb/search", json={"query": "does the k8 keyboard work on mac", "strategy": "bm25", "rewrite": False}
    )
    assert r.status_code == 200
    assert (seen[0]["strategy"], seen[0]["rewrite"], seen[0]["product_category"]) == ("bm25", False, None)

    kb.client.post("/api/kb/search", json={"query": "shipping", "product_category": "electronics"})
    assert (seen[1]["strategy"], seen[1]["rewrite"], seen[1]["product_category"]) == (
        "hybrid_rerank", True, "electronics"
    )


def test_search_rejects_unknown_strategy(kb):
    for payload in (
        {"query": "shipping", "strategy": "rerank_only"},
        {"query": "shipping", "product_category": "general"},  # the caller never asks for "general"
    ):
        assert kb.client.post("/api/kb/search", json=payload).status_code == 422, payload
