import asyncio
import threading
from pathlib import Path

import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.db.models import Conversation, KnowledgeChunk, Message
from app.knowledge.mining import MinedPair, Transcript
from app.knowledge.service import KbBusyError, KnowledgeService, MaterialError, MaterialInfo
from tests.knowledge.fakes import FakeEmbedder, FakeVectorStore, make_fake_pipeline

FAQ = """<!-- content_type: faq -->
# FAQ

## Delivery

### How much is shipping? | What is the delivery fee?

Standard delivery costs 4.99 USD.

### Do you ship abroad?

We ship to the EU and the UK.
"""

ROWS = "\n".join(f"| Model {i} | Long description of model number {i} with plenty of words |" for i in range(12))
POLICY = f"""<!-- content_type: policy -->
# Sizes

## Size table

| Model | Description |
| --- | --- |
{ROWS}
"""

MANUAL_BODY = "# Gift wrapping\n\nWe offer gift wrapping for a small fee on every order.\n"


def make_settings(tmp_path: Path) -> Settings:
    return Settings(llm_api_key="sk-test", kb_docs_dir=str(tmp_path), _env_file=None)


def write_materials(tmp_path: Path) -> None:
    (tmp_path / "faq.md").write_text(FAQ, encoding="utf-8")
    (tmp_path / "policy.md").write_text(POLICY, encoding="utf-8")
    manual = tmp_path / "manual"
    manual.mkdir()
    (manual / "old.md").write_text("<!-- content_type: manual -->\n# Old\n\nOld manual entry.\n", encoding="utf-8")


class GiftExtractor:
    async def __call__(self, transcripts: list[Transcript]) -> list[MinedPair]:
        return [
            MinedPair(
                question="Can I pay with a voucher code?",
                answer="Yes, enter the voucher at checkout.",
                category="payment",
                source_conversation_id=t.conversation_id,
            )
            for t in transcripts
        ]


def make_service(session_factory, tmp_path, *, embedder=None, store=None, extractor=None) -> KnowledgeService:
    return KnowledgeService(
        session_factory,
        embedder or FakeEmbedder(),
        store or FakeVectorStore(),
        make_settings(tmp_path),
        extractor=extractor,
    )


async def chunks(session_factory):
    async with session_factory() as s:
        return (await s.execute(select(KnowledgeChunk).order_by(KnowledgeChunk.id))).scalars().all()


def test_list_materials_counts(session_factory, tmp_path):
    write_materials(tmp_path)
    svc = make_service(session_factory, tmp_path)
    infos = {m.path: m for m in svc.list_materials()}
    assert set(infos) == {"faq.md", "policy.md"}  # manual/ is not a top-level material
    faq = infos["faq.md"]
    assert isinstance(faq, MaterialInfo)
    assert faq.content_type == "faq"
    assert faq.chars == len(FAQ)
    assert faq.lines == len(FAQ.splitlines())
    assert (faq.chunks, faq.key_clauses, faq.table_split) == (2, 1, False)
    policy = infos["policy.md"]
    assert policy.content_type == "policy"
    assert policy.chunks >= 2 and policy.table_split is True
    assert [c.answer for c in svc.preview_file("faq.md")][0] == "Standard delivery costs 4.99 USD."


def test_preview_file_rejects_paths_outside_docs_dir(session_factory, tmp_path):
    write_materials(tmp_path)
    svc = make_service(session_factory, tmp_path)
    with pytest.raises(ValueError):
        svc.preview_file("../outside.md")


async def test_preview_text_marks_duplicates(session_factory, tmp_path):
    write_materials(tmp_path)
    svc = make_service(session_factory, tmp_path)
    await svc.build_docs()
    count = len(await chunks(session_factory))
    body = FAQ.split("\n", 1)[1] + "\n### Is there a store?\n\nNo, we only sell online.\n"
    preview = await svc.preview_text(body, "faq")
    assert [(d.answer, dup) for d, dup in preview] == [
        ("Standard delivery costs 4.99 USD.", True),
        ("We ship to the EU and the UK.", True),
        ("No, we only sell online.", False),
    ]
    assert len(await chunks(session_factory)) == count  # dry run: nothing written


async def test_build_docs_ingests_materials_and_manual(session_factory, tmp_path):
    write_materials(tmp_path)
    svc = make_service(session_factory, tmp_path)
    first = await svc.build_docs()
    rows = await chunks(session_factory)
    assert first.inserted == len(rows) and first.inserted >= 5
    assert any(r.answer == "Old manual entry." for r in rows)
    again = await svc.build_docs()
    assert (again.inserted, again.duplicates) == (0, first.inserted)


async def test_add_manual_writes_file_and_ingests(session_factory, tmp_path):
    write_materials(tmp_path)
    store = FakeVectorStore()
    svc = make_service(session_factory, tmp_path, store=store)
    result = await svc.add_manual(MANUAL_BODY, "manual", vectorize=True)
    assert result.inserted == 1
    files = sorted(p.name for p in (tmp_path / "manual").glob("*-manual.md"))
    new = [f for f in files if f != "old.md"]
    assert len(new) == 1
    text = (tmp_path / "manual" / new[0]).read_text(encoding="utf-8")
    assert text.splitlines()[0] == "<!-- content_type: manual -->"
    assert MANUAL_BODY.strip() in text
    rows = await chunks(session_factory)
    assert [r.vectorize_status for r in rows] == ["done"]
    assert store.count() == 1


async def test_add_manual_duplicate_removes_file(session_factory, tmp_path):
    write_materials(tmp_path)
    svc = make_service(session_factory, tmp_path)
    await svc.add_manual(MANUAL_BODY, "manual", vectorize=False)
    before = sorted((tmp_path / "manual").iterdir())
    await asyncio.sleep(1.1)  # a new timestamp, so a leftover file would be visible
    dup = await svc.add_manual(MANUAL_BODY, "manual", vectorize=False)
    assert (dup.inserted, dup.duplicates) == (0, 1)
    assert sorted((tmp_path / "manual").iterdir()) == before


async def test_add_manual_rejects_unknown_type(session_factory, tmp_path):
    svc = make_service(session_factory, tmp_path)
    with pytest.raises(ValueError):
        await svc.add_manual(MANUAL_BODY, "mined", vectorize=False)


async def test_rebuild_restores_docs_manual_and_mined(session_factory, tmp_path):
    write_materials(tmp_path)
    store = FakeVectorStore()
    svc = make_service(session_factory, tmp_path, store=store, extractor=GiftExtractor())
    await svc.build_docs()
    await svc.add_manual(MANUAL_BODY, "manual", vectorize=False)
    async with session_factory() as s, s.begin():
        s.add(Conversation(id=1, user_id="u-1", status="已结束"))
        await s.flush()
        s.add_all(
            [
                Message(conversation_id=1, role="user", content="Can I pay with a voucher code?"),
                Message(conversation_id=1, role="assistant", content="Yes, enter the voucher at checkout."),
            ]
        )
    extract, dedupe = await svc.mine()
    assert (extract.pairs, dedupe.kept, dedupe.inserted) == (1, 1, 1)
    await svc.vectorize()
    before = await chunks(session_factory)
    store.vectors[999_999] = [0.0] * 64  # a stale vector that the rebuild must drop

    summary = await svc.rebuild()

    after = await chunks(session_factory)
    assert sorted((r.content_type, r.answer) for r in after) == sorted((r.content_type, r.answer) for r in before)
    assert {r.content_type for r in after} >= {"faq", "policy", "manual", "mined"}
    assert any(r.answer.startswith("We offer gift wrapping") for r in after)
    assert all(r.vectorize_status == "done" for r in after)
    assert store.count() == len(after)
    assert 999_999 not in store.vectors
    assert summary["vectorized"] == len(after) and summary["remaining"] == 0
    status = await svc.status()
    assert status.consistent and status.total == len(after)
    mining = await svc.mining_status()
    assert mining == {
        "extracted": 0,
        "kept": 1,
        "discarded": 0,
        "batches": 1,
        "mined_conversations": 1,
        "empty_conversations": 0,
    }
    staged = await svc.staging_rows()
    assert [(r["question"], r["status"]) for r in staged] == [("Can I pay with a voucher code?", "kept")]


async def test_mine_without_extractor_raises(session_factory, tmp_path):
    svc = make_service(session_factory, tmp_path)
    with pytest.raises(RuntimeError):
        await svc.mine()


async def test_search_delegates_to_the_pipeline_with_route_scores(session_factory, tmp_path):
    write_materials(tmp_path)
    embedder, store = FakeEmbedder(), FakeVectorStore()
    pipeline = make_fake_pipeline(session_factory, embedder=embedder, store=store)
    svc = KnowledgeService(
        session_factory, embedder, store, make_settings(tmp_path), extractor=None, pipeline=pipeline
    )
    await svc.build_docs()
    await svc.vectorize()
    result, scores = await svc.search("How much is shipping?", strategy="hybrid")
    assert result.strategy == "hybrid" and result.standard_question == "How much is shipping?"
    assert result.items[0].answer == "Standard delivery costs 4.99 USD."
    assert {e.chunk_id for e in result.items} <= set(scores)
    assert scores[result.items[0].chunk_id]["rrf"] == pytest.approx(result.items[0].retrieval_score)


async def test_search_without_pipeline_raises(session_factory, tmp_path):
    with pytest.raises(RuntimeError):
        await make_service(session_factory, tmp_path).search("shipping")


async def test_get_chunk_only_serves_done_rows(session_factory, tmp_path):
    write_materials(tmp_path)
    svc = make_service(session_factory, tmp_path)
    ids = (await svc.build_docs()).chunk_ids
    assert await svc.get_chunk(ids[0]) is None  # pending
    await svc.vectorize()
    row = await svc.get_chunk(ids[0])
    assert row is not None and row.id == ids[0]
    assert await svc.get_chunk(999_999) is None


class GatedStore(FakeVectorStore):
    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def ensure_collection(self) -> None:
        self.entered.set()
        self.release.wait(5)


async def test_concurrent_long_task_raises_busy(session_factory, tmp_path):
    write_materials(tmp_path)
    store = GatedStore()
    svc = make_service(session_factory, tmp_path, store=store)
    running = asyncio.create_task(svc.vectorize())
    for _ in range(100):
        if store.entered.is_set():
            break
        await asyncio.sleep(0.01)
    assert store.entered.is_set()
    try:
        for call in (svc.build_docs, svc.rebuild, svc.seed_history, lambda: svc.vectorize(limit=1)):
            with pytest.raises(KbBusyError):
                await asyncio.wait_for(call(), timeout=1)
        with pytest.raises(KbBusyError):
            await asyncio.wait_for(svc.add_manual(MANUAL_BODY, "manual", vectorize=False), timeout=1)
        assert [p.name for p in (tmp_path / "manual").iterdir()] == ["old.md"]  # busy: no file written
        await svc.status()  # read-only calls are not blocked
    finally:
        store.release.set()
        await running
    await svc.build_docs()  # the lock is free again


def test_invalid_material_raises_material_error(session_factory, tmp_path):
    write_materials(tmp_path)
    (tmp_path / "broken.md").write_text("# No header\n\nText.\n", encoding="utf-8")
    svc = make_service(session_factory, tmp_path)
    assert svc.material_paths() == ["broken.md", "faq.md", "policy.md"]  # cheap: no chunking
    for call in (svc.list_materials, lambda: svc.preview_file("broken.md")):
        with pytest.raises(MaterialError) as info:
            call()
        assert str(info.value) == "Material broken.md is invalid: first line must be '<!-- content_type: <type> -->'"
        assert isinstance(info.value, ValueError)


# --- final-review fixes -------------------------------------------------


async def test_build_reports_chunks_no_longer_matching_any_material(session_factory, tmp_path):
    write_materials(tmp_path)
    store = FakeVectorStore()
    svc = make_service(session_factory, tmp_path, store=store, extractor=GiftExtractor())
    first = await svc.build_docs()
    assert first.stale == 0
    # A mined chunk has no material behind it: it must never count as stale.
    async with session_factory() as s, s.begin():
        s.add(Conversation(id=1, user_id="u-1", status="closed"))
        await s.flush()
        s.add_all(
            [
                Message(conversation_id=1, role="user", content="Can I pay with a voucher code?"),
                Message(conversation_id=1, role="assistant", content="Yes, enter the voucher at checkout."),
            ]
        )
    await svc.mine()

    # Edit one answer in faq.md: the old chunk stays in knowledge_chunks but matches nothing any more.
    faq = tmp_path / "faq.md"
    faq.write_text(faq.read_text(encoding="utf-8").replace("4.99 USD", "5.49 USD"), encoding="utf-8")
    again = await svc.build_docs()
    assert (again.inserted, again.stale) == (1, 1)

    # Removing a manual entry makes its chunk stale too.
    (tmp_path / "manual" / "old.md").unlink()
    assert (await svc.build_docs()).stale == 2


async def test_rebuild_mysql_failure_leaves_milvus_untouched(session_factory, engine, tmp_path):
    from sqlalchemy import event

    write_materials(tmp_path)
    store = FakeVectorStore()
    svc = make_service(session_factory, tmp_path, store=store)
    await svc.build_docs()
    await svc.vectorize()
    vectors_before = dict(store.vectors)

    def fail_delete(conn, cursor, statement, params, context, executemany):
        if statement.lstrip().upper().startswith("DELETE FROM KNOWLEDGE_CHUNKS"):
            raise RuntimeError("simulated MySQL failure")

    event.listen(engine.sync_engine, "before_cursor_execute", fail_delete)
    try:
        with pytest.raises(RuntimeError):
            await svc.rebuild()
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", fail_delete)
    # MySQL rolled back (rows still done) and Milvus was never dropped: still consistent.
    assert store.vectors == vectors_before
    assert all(r.vectorize_status == "done" for r in await chunks(session_factory))
    assert (await svc.status()).consistent


async def test_add_manual_keeps_file_when_cancelled_after_commit(session_factory, tmp_path):
    write_materials(tmp_path)

    def cancelling_factory():
        session = session_factory()
        original_close = session.close

        async def close():
            await original_close()
            raise asyncio.CancelledError

        session.close = close
        return session

    svc = make_service(cancelling_factory, tmp_path)
    with pytest.raises(asyncio.CancelledError):
        await svc.add_manual(MANUAL_BODY, "manual", vectorize=False)
    rows = await chunks(session_factory)
    assert [r.answer for r in rows] == [MANUAL_BODY.split("\n\n", 1)[1].strip()]  # the insert committed
    new = [p for p in (tmp_path / "manual").glob("*-manual.md")]
    assert len(new) == 1  # so the file that backs the chunk must stay


async def test_add_manual_removes_file_when_insert_fails(session_factory, engine, tmp_path):
    from sqlalchemy import event

    write_materials(tmp_path)
    svc = make_service(session_factory, tmp_path)

    def fail_insert(conn, cursor, statement, params, context, executemany):
        if statement.lstrip().upper().startswith("INSERT INTO KNOWLEDGE_CHUNKS"):
            raise RuntimeError("simulated insert failure")

    event.listen(engine.sync_engine, "before_cursor_execute", fail_insert)
    try:
        with pytest.raises(RuntimeError):
            await svc.add_manual(MANUAL_BODY, "manual", vectorize=False)
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", fail_insert)
    assert list((tmp_path / "manual").glob("*-manual.md")) == []
    assert await chunks(session_factory) == []
