from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from app.api.deps import get_eval_scheduler, get_knowledge_service
from app.db.models import LowConfidenceQuestion, ReviewQueue
from app.knowledge.ingest import IngestResult
from app.knowledge.vector_store import KnowledgeUnavailableError
from app.knowledge.vectorize import VectorizeResult


@dataclass
class FakeKnowledge:
    texts: list[tuple[str, str, bool]] = field(default_factory=list)
    vectorize_calls: int = 0
    vectorize_fail: Exception | None = None
    add_fail: Exception | None = None

    async def add_manual(self, text: str, content_type: str, *, vectorize: bool) -> IngestResult:
        if self.add_fail is not None:
            raise self.add_fail
        self.texts.append((text, content_type, vectorize))
        return IngestResult(inserted=1, duplicates=0, chunk_ids=[5])

    async def vectorize(self, limit=None) -> VectorizeResult:
        self.vectorize_calls += 1
        if self.vectorize_fail is not None:
            raise self.vectorize_fail
        return VectorizeResult(processed=1, remaining=0)


@dataclass
class FakeScheduler:
    calls: int = 0

    def request_retrieval_run(self) -> None:
        self.calls += 1


async def _row(session_factory, question="how long is the warranty", count=1, status="待审", approved=None) -> int:
    async with session_factory() as session, session.begin():
        row = ReviewQueue(
            normalized_question=question, occurrence_count=count, review_status=status, approved_answer=approved
        )
        session.add(row)
        await session.flush()
        return row.id


async def _status(session_factory, review_id: int) -> tuple[str, str | None]:
    async with session_factory() as session:
        row = (await session.execute(select(ReviewQueue).where(ReviewQueue.id == review_id))).scalar_one()
        return row.review_status, row.approved_answer


def _wire(env) -> tuple[FakeKnowledge, FakeScheduler]:
    knowledge, scheduler = FakeKnowledge(), FakeScheduler()
    env.client.app.dependency_overrides[get_knowledge_service] = lambda: knowledge
    env.client.app.dependency_overrides[get_eval_scheduler] = lambda: scheduler
    return knowledge, scheduler


async def test_queue_lists_by_occurrence(env):
    low = await _row(env.session_factory, "a", count=1)
    high = await _row(env.session_factory, "b", count=4)
    done = await _row(env.session_factory, "c", count=9, status="通过", approved="x")

    everything = env.client.get("/api/review/queue").json()
    pending = env.client.get("/api/review/queue", params={"status": "待审"}).json()

    assert [r["id"] for r in everything] == [done, high, low]
    assert [r["id"] for r in pending] == [high, low]
    assert env.client.get("/api/review/queue", params={"status": "bogus"}).status_code == 422


async def test_detail_includes_originals_and_snapshots(env):
    rid = await _row(env.session_factory)
    async with env.session_factory() as session, session.begin():
        session.add(
            LowConfidenceQuestion(
                raw_question="warranty??",
                source="user_feedback",
                reason="message_id=3",
                retrieved_chunks={"items": [{"chunk_id": 7}]},
                matched_review_id=rid,
            )
        )
        session.add(LowConfidenceQuestion(raw_question="warranty length", source="self_check", matched_review_id=rid))

    body = env.client.get(f"/api/review/queue/{rid}").json()

    assert body["normalized_question"] == "how long is the warranty"
    assert body["recurring"] is False
    assert [o["raw_question"] for o in body["originals"]] == ["warranty??", "warranty length"]
    assert body["originals"][0]["retrieved_chunks"] == {"items": [{"chunk_id": 7}]}
    assert body["originals"][1]["retrieved_chunks"] is None
    assert set(body["originals"][0]) == {"id", "raw_question", "source", "reason", "created_at", "retrieved_chunks"}
    assert env.client.get("/api/review/queue/9999").status_code == 404


async def test_approve_writes_kb_and_marks_approved(env):
    knowledge, scheduler = _wire(env)
    rid = await _row(env.session_factory)

    response = env.client.post(f"/api/review/queue/{rid}/approve", json={"approved_answer": "  Two years.  "})

    assert response.status_code == 200
    assert response.json() == {"status": "通过", "inserted": 1, "duplicates": 0, "vectorized": True, "note": None}
    assert knowledge.texts == [("# Flywheel answers\n\n## how long is the warranty\n\nTwo years.\n", "faq", False)]
    assert await _status(env.session_factory, rid) == ("通过", "Two years.")
    assert scheduler.calls == 1


async def test_approve_twice_conflicts(env):
    knowledge, scheduler = _wire(env)
    rid = await _row(env.session_factory)
    body = {"approved_answer": "Two years."}

    first = env.client.post(f"/api/review/queue/{rid}/approve", json=body)
    second = env.client.post(f"/api/review/queue/{rid}/approve", json=body)

    assert (first.status_code, second.status_code) == (200, 409)
    assert len(knowledge.texts) == 1
    assert scheduler.calls == 1


async def test_approve_vectorize_failure_keeps_approval(env):
    knowledge, scheduler = _wire(env)
    knowledge.vectorize_fail = KnowledgeUnavailableError("down")
    rid = await _row(env.session_factory)

    response = env.client.post(f"/api/review/queue/{rid}/approve", json={"approved_answer": "Two years."})

    assert response.status_code == 200
    assert response.json()["vectorized"] is False and response.json()["note"]
    assert await _status(env.session_factory, rid) == ("通过", "Two years.")
    assert scheduler.calls == 0


async def test_approve_without_scheduler_still_works(env):
    _wire(env)
    env.client.app.dependency_overrides[get_eval_scheduler] = lambda: None
    rid = await _row(env.session_factory)

    assert env.client.post(f"/api/review/queue/{rid}/approve", json={"approved_answer": "ok"}).status_code == 200


async def test_approve_mysql_error_is_503_and_keeps_status(env):
    knowledge, scheduler = _wire(env)
    knowledge.add_fail = OperationalError("insert", {}, Exception("gone"))
    rid = await _row(env.session_factory)

    response = env.client.post(f"/api/review/queue/{rid}/approve", json={"approved_answer": "ok"})

    assert response.status_code == 503
    assert await _status(env.session_factory, rid) == ("待审", None)
    assert scheduler.calls == 0


async def test_approve_validates_body_and_missing_row(env):
    knowledge, _ = _wire(env)
    rid = await _row(env.session_factory)

    assert env.client.post(f"/api/review/queue/{rid}/approve", json={"approved_answer": "   "}).status_code == 422
    too_long = {"approved_answer": "x" * 2001}
    assert env.client.post(f"/api/review/queue/{rid}/approve", json=too_long).status_code == 422
    assert env.client.post("/api/review/queue/9999/approve", json={"approved_answer": "ok"}).status_code == 404
    assert knowledge.texts == []


async def test_reject_then_approve_conflicts(env):
    knowledge, scheduler = _wire(env)
    rid = await _row(env.session_factory)

    assert env.client.post(f"/api/review/queue/{rid}/reject").json() == {"status": "驳回"}
    again = env.client.post(f"/api/review/queue/{rid}/reject")
    approve = env.client.post(f"/api/review/queue/{rid}/approve", json={"approved_answer": "ok"})

    assert (again.status_code, approve.status_code) == (409, 409)
    assert knowledge.texts == [] and scheduler.calls == 0
    assert await _status(env.session_factory, rid) == ("驳回", None)
    assert env.client.post("/api/review/queue/9999/reject").status_code == 404


async def test_eval_runs_ascending(env):
    from app.repositories.review import ReviewRepository

    repo = ReviewRepository(env.session_factory)
    first = await repo.add_eval_run(10, {"recall_at_5": 0.8, "retrieval_only": True})
    second = await repo.add_eval_run(10, {"recall_at_5": 0.9, "retrieval_only": False})

    body = env.client.get("/api/review/eval-runs").json()

    assert [r["id"] for r in body] == [first, second]
    assert body[1]["metrics"]["recall_at_5"] == 0.9 and body[0]["triggered_by"] == "手动"


async def test_approve_with_edited_question_uses_and_stores_it(env):
    """Spec 4: the reviewer may rewrite the question (e.g. an identifier the normalizer missed)."""
    knowledge, _ = _wire(env)
    rid = await _row(env.session_factory)

    response = env.client.post(
        f"/api/review/queue/{rid}/approve",
        json={"approved_answer": "Two years.", "normalized_question": "  How long is the X200 warranty?  "},
    )

    assert response.status_code == 200
    assert knowledge.texts == [("# Flywheel answers\n\n## How long is the X200 warranty?\n\nTwo years.\n", "faq", False)]
    async with env.session_factory() as session:
        row = (await session.execute(select(ReviewQueue).where(ReviewQueue.id == rid))).scalar_one()
    assert (row.review_status, row.normalized_question) == ("通过", "How long is the X200 warranty?")


async def test_approve_rejects_blank_or_overlong_question(env):
    knowledge, _ = _wire(env)
    rid = await _row(env.session_factory)
    for question in ("   ", "q" * 513):
        response = env.client.post(
            f"/api/review/queue/{rid}/approve", json={"approved_answer": "x", "normalized_question": question}
        )
        assert response.status_code == 422
    assert knowledge.texts == []
    assert await _status(env.session_factory, rid) == ("待审", None)

async def test_approve_while_kb_busy_is_503_and_stays_pending(env):
    """A KB job holding the lock is not 'already reviewed': a distinct status and detail, the row stays pending."""
    from app.knowledge.service import KbBusyError

    knowledge, scheduler = _wire(env)
    knowledge.add_fail = KbBusyError("busy")
    rid = await _row(env.session_factory)

    busy = env.client.post(f"/api/review/queue/{rid}/approve", json={"approved_answer": "Two years."})

    assert busy.status_code == 503
    assert busy.json()["detail"] == "Another knowledge-base job is running."
    assert await _status(env.session_factory, rid) == ("待审", None)
    assert scheduler.calls == 0
    knowledge.add_fail = None
    assert env.client.post(f"/api/review/queue/{rid}/approve", json={"approved_answer": "Two years."}).status_code == 200


async def test_approve_mysql_blip_on_status_update_is_503(env, monkeypatch):
    from app.repositories.review import ReviewRepository

    _wire(env)
    rid = await _row(env.session_factory)

    async def down(self, *args, **kwargs):
        raise OperationalError("UPDATE", {}, Exception("gone"))

    monkeypatch.setattr(ReviewRepository, "set_status", down)
    response = env.client.post(f"/api/review/queue/{rid}/approve", json={"approved_answer": "Two years."})
    assert response.status_code == 503
