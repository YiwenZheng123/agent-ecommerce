"""SSE contract of /api/chat/stream over a fake GraphRunner (graph behaviour: tests/graph/test_runner.py)."""

import asyncio
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from sqlalchemy.exc import OperationalError

from app.api import deps
from app.api.deps import get_conversation_repository
from app.graph.runner import Options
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
        ("done", {"conversation_id": 1}),
    ]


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
        ("done", {"conversation_id": 1}),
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
