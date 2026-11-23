from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import select

from app.api.deps import get_flywheel, get_tracing
from app.db.models import LowConfidenceQuestion
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository

SNAPSHOT = {"items": [{"chunk_id": 7, "score": 0.4}]}


async def _seed(session_factory, user_id: str = "alice") -> tuple[int, int, int]:
    """One finished turn: returns (conversation_id, user message id, assistant message id)."""
    cid = await ConversationRepository(session_factory).create(user_id)
    ids = await MessageRepository(session_factory).append_turn(
        cid, [HumanMessage(content="how long is shipping"), AIMessage(content="3 days")]
    )
    return cid, ids.messages[0], ids.messages[1]


async def _pool(session_factory) -> list[LowConfidenceQuestion]:
    async with session_factory() as session:
        return list((await session.execute(select(LowConfidenceQuestion).order_by(LowConfidenceQuestion.id))).scalars())


def _post(env, cid, message_id, rating="down", user_id="alice"):
    return env.client.post(
        f"/api/conversations/{cid}/feedback", json={"user_id": user_id, "message_id": message_id, "rating": rating}
    )


async def test_feedback_down_pools_with_snapshot(env):
    cid, _, mid = await _seed(env.session_factory)
    env.runner.snapshot = SNAPSHOT

    response = _post(env, cid, mid)

    assert response.status_code == 200
    rows = await _pool(env.session_factory)
    assert len(rows) == 1
    assert response.json() == {"pooled": True, "pool_id": rows[0].id}
    assert rows[0].raw_question == "how long is shipping"
    assert rows[0].source == "user_feedback"
    assert rows[0].reason == f"message_id={mid}"
    assert rows[0].conversation_id == cid
    assert rows[0].retrieved_chunks == SNAPSHOT
    assert env.runner.snapshot_calls == [(cid, mid)]


async def test_feedback_down_without_checkpoint_still_pools(env):
    cid, _, mid = await _seed(env.session_factory)
    env.runner.snapshot = None

    response = _post(env, cid, mid)

    assert response.status_code == 200 and response.json()["pooled"] is True
    rows = await _pool(env.session_factory)
    assert len(rows) == 1 and rows[0].retrieved_chunks is None


async def test_feedback_down_idempotent(env):
    cid, _, mid = await _seed(env.session_factory)

    first = _post(env, cid, mid).json()
    second = _post(env, cid, mid)

    assert second.status_code == 200
    assert second.json() == {"pooled": False, "pool_id": first["pool_id"]}
    assert len(await _pool(env.session_factory)) == 1


async def test_feedback_rejects_foreign_or_user_message(env):
    cid, user_mid, mid = await _seed(env.session_factory)
    other_cid, _, other_mid = await _seed(env.session_factory, "bob")

    assert _post(env, cid, user_mid).status_code == 404  # a user message
    assert _post(env, cid, other_mid).status_code == 404  # a message of another conversation
    assert _post(env, cid, 99999).status_code == 404
    assert _post(env, cid, mid, user_id="bob").status_code == 404  # not the owner
    assert _post(env, 99999, mid).status_code == 404
    assert await _pool(env.session_factory) == []


async def test_feedback_up_not_pooled(env):
    cid, _, mid = await _seed(env.session_factory)

    response = _post(env, cid, mid, rating="up")

    assert response.status_code == 200
    assert response.json() == {"pooled": False, "pool_id": None}
    assert await _pool(env.session_factory) == []
    assert env.runner.snapshot_calls == []


async def test_feedback_down_schedules_flywheel(env):
    class Spy:
        def __init__(self):
            self.calls = []

        def schedule(self, ids):
            self.calls.append(list(ids))

    spy = Spy()
    env.client.app.dependency_overrides[get_flywheel] = lambda: spy
    cid, _, mid = await _seed(env.session_factory)

    body = _post(env, cid, mid).json()
    _post(env, cid, mid)  # idempotent repeat: nothing new to schedule

    assert spy.calls == [[body["pool_id"]]]


async def test_feedback_validates_body(env):
    cid, _, mid = await _seed(env.session_factory)

    assert _post(env, cid, mid, rating="meh").status_code == 422
    assert _post(env, cid, 0).status_code == 422
    assert _post(env, cid, mid, user_id="  ").status_code == 422


class SpyTracing:
    enabled = True

    def __init__(self):
        self.scores = []

    def score_feedback(self, trace_id, value):
        self.scores.append((trace_id, value))


async def test_feedback_down_scores_the_turn_trace(env):
    spy = SpyTracing()
    env.client.app.dependency_overrides[get_tracing] = lambda: spy
    cid, _, mid = await _seed(env.session_factory)
    env.runner.trace_id = "abc123"

    assert _post(env, cid, mid).json()["pooled"] is True
    _post(env, cid, mid)  # idempotent repeat: not scored twice
    _post(env, cid, mid, rating="up")

    assert spy.scores == [("abc123", 0)]


async def test_feedback_down_without_trace_skips_score(env):
    spy = SpyTracing()
    env.client.app.dependency_overrides[get_tracing] = lambda: spy
    cid, _, mid = await _seed(env.session_factory)

    assert _post(env, cid, mid).json()["pooled"] is True
    assert spy.scores == []
