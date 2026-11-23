"""SSE contract of /api/chat/stream over a fake GraphRunner (graph behaviour: tests/graph/test_runner.py)."""

import asyncio
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from sqlalchemy.exc import OperationalError

from app.api import deps
from app.api.deps import get_conversation_repository
from app.graph.runner import OrderPicker, Options, Paused, TurnDone
from app.knowledge.citations import Citation
from app.services.chat_service import Citations, TextDelta, ToolStatus
from tests.api.conftest import parse_sse

ERROR_TEXT = "Upstream model request failed. Please try again later."


def _post(client, message="Hi", conversation_id=None, user_id="u1"):
    return client.post(
        "/api/chat/stream",
        json={"conversation_id": conversation_id, "user_id": user_id, "message": message},
    )


def test_new_conversation_frames(env):
    response = _post(env.client)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert parse_sse(response.text) == [
        ("conversation", {"conversation_id": 1}),
        (None, {"delta": "Hel"}),
        (None, {"delta": "lo"}),
        ("done", {"conversation_id": 1, "paused": False}),
    ]


def test_chat_done_carries_message_id(make_env):
    env = make_env(events=[TextDelta("Hi"), TurnDone(42, [7])])
    events = parse_sse(_post(env.client).text)
    assert events[-1] == ("done", {"conversation_id": 1, "paused": False, "message_id": 42})


def test_chat_done_omits_message_id_when_none(make_env):
    env = make_env(events=[TextDelta("Hi"), TurnDone(None, [])])
    assert parse_sse(_post(env.client).text)[-1] == ("done", {"conversation_id": 1, "paused": False})


def test_request_fields_reach_runner(env):
    _post(env.client, message="Where is order 1011?", user_id="customer-a")
    response = _post(env.client, message="And now?", conversation_id=1, user_id="customer-a")
    assert parse_sse(response.text)[0] == ("conversation", {"conversation_id": 1})
    assert env.runner.calls == [(1, "Where is order 1011?", "customer-a"), (1, "And now?", "customer-a")]


def test_tool_frames_order(make_env):
    env = make_env(
        events=[
            ToolStatus("c1", "query_order", "running", None),
            ToolStatus("c1", "query_order", "done", True),
            TextDelta("Shipped."),
        ]
    )
    events = parse_sse(_post(env.client).text)
    assert [e for e, _ in events] == ["conversation", "tool", "tool", None, "done"]
    assert events[1][1] == {"call_id": "c1", "name": "query_order", "status": "running", "ok": None}
    assert events[2][1] == {"call_id": "c1", "name": "query_order", "status": "done", "ok": True}
    assert events[3][1] == {"delta": "Shipped."}


def test_chat_stream_emits_citations_event(make_env):
    env = make_env(
        events=[
            TextDelta("Shipping is free over $50 [1]."),
            Citations(
                [
                    Citation(1, 7, "Delivery", "How much does shipping cost?", "Free over $50."),
                    Citation(2, 8, "Returns", "Can I return it?", "Within 30 days."),
                ]
            ),
        ]
    )
    events = parse_sse(_post(env.client).text)
    assert [e for e, _ in events] == ["conversation", None, "citations", "done"]
    assert events[2][1] == {
        "citations": [
            {"n": 1, "chunk_id": 7, "section_path": "Delivery", "question": "How much does shipping cost?"},
            {"n": 2, "chunk_id": 8, "section_path": "Returns", "question": "Can I return it?"},
        ]
    }


def test_stream_emits_options_before_done(make_env):
    env = make_env(events=[TextDelta("Sorry to hear that."), Options(["human", "ticket"])])
    events = parse_sse(_post(env.client).text)
    assert events == [
        ("conversation", {"conversation_id": 1}),
        (None, {"delta": "Sorry to hear that."}),
        ("options", {"options": ["human", "ticket"]}),
        ("done", {"conversation_id": 1, "paused": False}),
    ]


def test_unknown_conversation_404(env):
    response = _post(env.client, conversation_id=99)
    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found."
    assert env.runner.calls == []


def test_other_users_conversation_404(env):
    _post(env.client, user_id="u1")
    response = _post(env.client, conversation_id=1, user_id="u2")
    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found."
    assert len(env.runner.calls) == 1


def test_db_unavailable_503(env):
    class BrokenRepository:
        async def create(self, user_id):
            raise OperationalError("INSERT", {}, Exception("db down"))

        async def get_owned(self, conversation_id, user_id):
            raise OperationalError("SELECT", {}, Exception("db down"))

    env.client.app.dependency_overrides[get_conversation_repository] = BrokenRepository
    response = _post(env.client)
    assert response.status_code == 503
    assert response.json()["detail"] == "Database unavailable. Please try again later."


def test_upstream_failure_error_frame(make_env):
    env = make_env(events=[TextDelta("Par")], fail=RuntimeError("upstream boom"))
    response = _post(env.client)
    events = parse_sse(response.text)
    assert events == [
        ("conversation", {"conversation_id": 1}),
        (None, {"delta": "Par"}),
        ("error", {"error": ERROR_TEXT}),
    ]
    assert "upstream boom" not in response.text


@pytest.mark.parametrize(
    "payload",
    [
        {"user_id": "u1", "message": "   "},
        {"user_id": "u1", "message": "x" * 4001},
        {"user_id": "", "message": "hi"},
        {"user_id": "   ", "message": "hi"},
        {"user_id": "u" * 65, "message": "hi"},
        {"message": "hi"},
        {"user_id": "u1", "message": "hi", "conversation_id": 0},
    ],
)
def test_validation_422(env, payload):
    response = env.client.post("/api/chat/stream", json=payload)
    assert response.status_code == 422
    assert env.runner.calls == []


def test_lifespan_opens_checkpointer_and_runner_is_built_once(make_env, monkeypatch, tmp_path):
    env = make_env()
    app = env.client.app
    app.dependency_overrides.clear()
    built = []
    monkeypatch.setattr(deps, "build_graph_runner", lambda saver: built.append(saver) or object())
    with env.client:  # runs the lifespan (KB_PRELOAD=false, cwd = tmp_path)
        saver = app.state.checkpointer
        assert isinstance(saver, AsyncSqliteSaver)
        assert (tmp_path / "data" / "checkpoints.sqlite").exists()
        request = SimpleNamespace(app=app)
        first = asyncio.run(deps.get_graph_runner(request))
        assert asyncio.run(deps.get_graph_runner(request)) is first
        assert built == [saver]


# --- /api/chat/resume (spec 8.2) ---------------------------------------------------------------------------

NO_PENDING = "No order selection is pending for this conversation."
NO_ORDER = "Can I return what I bought?"
PICKER = {
    "kind": "order_picker",
    "orders": [{"order_id": "1003", "status": "delivered", "created_at": "2026-11-01T10:00:00", "items": []}],
    "allow_policy_only": True,
    "reason": "missing",
}


def _resume(client, conversation_id=1, order_id="1003", user_id="u1"):
    return client.post(
        "/api/chat/resume",
        json={"conversation_id": conversation_id, "user_id": user_id, "order_id": order_id},
    )


@pytest.fixture
def real_env(make_env, session_factory):
    """The API over a real GraphRunner (InMemorySaver, seeded KB): a refund turn first, then chitchat turns."""
    from langgraph.checkpoint.memory import InMemorySaver

    from tests.graph.test_runner_resume import refund_runner

    env = make_env()
    runner = asyncio.run(refund_runner(session_factory, InMemorySaver(), intents=("after_sales", "chitchat")))
    env.client.app.dependency_overrides[deps.get_graph_runner] = lambda: runner
    env.runner = runner
    return env


def test_resume_sse_event_order(make_env):
    picker = OrderPicker(PICKER["orders"], True, "missing")
    env = make_env(events=[picker, Paused()])
    paused = parse_sse(_post(env.client, message=NO_ORDER).text)
    assert paused == [
        ("conversation", {"conversation_id": 1}),
        ("order_picker", {"orders": PICKER["orders"], "allow_policy_only": True, "reason": "missing"}),
        ("done", {"conversation_id": 1, "paused": True}),
    ]
    env.runner.picker = PICKER
    env.runner.resume_events = [TextDelta("Order 1003 "), TextDelta("can be returned."), Options(["refund", "human"])]
    response = _resume(env.client, order_id="1003")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert parse_sse(response.text) == [
        ("conversation", {"conversation_id": 1}),
        (None, {"delta": "Order 1003 "}),
        (None, {"delta": "can be returned."}),
        ("options", {"options": ["refund", "human"]}),
        ("done", {"conversation_id": 1, "paused": False}),
    ]
    assert env.runner.resume_calls == [(1, "1003", "u1")]


def test_resume_policy_only_null_order(make_env):
    env = make_env()
    _post(env.client, message=NO_ORDER)
    env.runner.picker = PICKER
    response = _resume(env.client, order_id=None)
    assert response.status_code == 200
    assert env.runner.resume_calls == [(1, None, "u1")]


def test_resume_without_pending_409(env):
    _post(env.client)
    response = _resume(env.client)
    assert response.status_code == 409
    assert response.json()["detail"] == NO_PENDING
    assert env.runner.resume_calls == []


def test_resume_other_users_conversation_404(env):
    _post(env.client, user_id="u1")
    env.runner.picker = PICKER
    response = _resume(env.client, user_id="u2")
    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found."
    assert _resume(env.client, conversation_id=99).status_code == 404
    assert env.runner.resume_calls == []


def test_resume_lost_race_ends_with_error_event(make_env):
    """The pre-check passed but another request consumed the picker before the lock was taken."""
    from app.graph.runner import NoPendingSelection

    env = make_env()
    _post(env.client)
    env.runner.picker = PICKER
    env.runner.resume_fail = NoPendingSelection()
    response = _resume(env.client)
    assert response.status_code == 200
    assert parse_sse(response.text) == [
        ("conversation", {"conversation_id": 1}),
        ("error", {"error": NO_PENDING}),
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {"user_id": "u1", "order_id": "1003"},
        {"conversation_id": 0, "user_id": "u1", "order_id": "1003"},
        {"conversation_id": 1, "user_id": "   ", "order_id": "1003"},
        {"conversation_id": 1, "user_id": "u1", "order_id": "abc"},
        {"conversation_id": 1, "user_id": "u1", "order_id": "123"},
        {"conversation_id": 1, "user_id": "u1", "order_id": "1" * 13},
        {"conversation_id": 1, "user_id": "u1"},  # order_id omitted: policy-only needs an explicit null
    ],
)
def test_resume_validation_422(env, payload):
    response = env.client.post("/api/chat/resume", json=payload)
    assert response.status_code == 422
    assert env.runner.resume_calls == []


def test_resume_after_new_message_is_409(real_env):
    first = parse_sse(_post(real_env.client, message=NO_ORDER).text)
    assert [e for e, _ in first] == ["conversation", "order_picker", "done"]
    assert first[-1][1] == {"conversation_id": 1, "paused": True}
    second = parse_sse(_post(real_env.client, message="hi", conversation_id=1).text)
    assert second[-1] == ("done", {"conversation_id": 1, "paused": False, "message_id": 2})
    response = _resume(real_env.client, order_id="1003")
    assert response.status_code == 409
    assert response.json()["detail"] == NO_PENDING


def test_resume_rejects_order_not_offered(real_env):
    events = parse_sse(_post(real_env.client, message=NO_ORDER, user_id="customer-a").text)
    assert ("done", {"conversation_id": 1, "paused": True}) in events
    response = _resume(real_env.client, order_id="1012", user_id="customer-a")  # 1012 belongs to customer-b
    assert response.status_code == 422
    snapshot = asyncio.run(real_env.runner._graph.aget_state({"configurable": {"thread_id": "1"}}))
    assert snapshot.next == ("pick_order",)


def test_resume_real_runner_completes_turn(real_env):
    _post(real_env.client, message=NO_ORDER)
    response = _resume(real_env.client, order_id="1003")
    events = parse_sse(response.text)
    assert events[0] == ("conversation", {"conversation_id": 1})
    assert events[-1] == ("done", {"conversation_id": 1, "paused": False, "message_id": 2})
    assert any(e is None for e, _ in events[1:-1])  # at least one message delta
    assert asyncio.run(real_env.runner.pending_picker(1)) is None


def test_chat_rejects_message_over_user_input_budget(make_env, monkeypatch):
    # 11 chars: divisor 1 -> 11 tokens (> 10, rejected); the default divisor would accept it.
    monkeypatch.setenv("MAX_USER_INPUT_TOKENS", "10")
    monkeypatch.setenv("TOKEN_CHARS_PER_TOKEN", "1")
    env = make_env()  # TestClient is not entered as a context manager: lifespan never runs
    response = _post(env.client, message="你" * 11)
    assert response.status_code == 422
    assert "message too long" in str(response.json()["detail"])
    assert env.runner.calls == []
    # exactly at the limit passes, and no conversation row was created by the rejected request
    ok = _post(env.client, message="你" * 10)
    assert parse_sse(ok.text)[0] == ("conversation", {"conversation_id": 1})


def test_chat_input_check_uses_settings_divisor_not_stale_global(make_env, monkeypatch):
    from app.memory import tokens

    monkeypatch.setenv("MAX_USER_INPUT_TOKENS", "10")
    monkeypatch.setenv("TOKEN_CHARS_PER_TOKEN", "4")
    env = make_env()
    tokens.configure(1.0)  # stale global that disagrees with settings
    try:
        assert _post(env.client, message="你" * 30).status_code == 200  # 30/4 -> 8 tokens
    finally:
        tokens.configure(tokens.DEFAULT_CHARS_PER_TOKEN)
