import asyncio
import json

import pytest
from langchain_core.messages import AIMessageChunk
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from app.api.deps import get_conversation_repository
from app.db.models import Message
from app.knowledge.pipeline import Evidence, PipelineResult
from tests.api.conftest import parse_sse
from tests.fakes import tool_call_chunks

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


def test_tool_frames_order(make_env):
    env = make_env(
        responses=[
            tool_call_chunks("c1", "query_order", '{"order_id": "1001"}'),
            [AIMessageChunk(content="Shipped.")],
        ]
    )
    events = parse_sse(_post(env.client).text)
    assert [e for e, _ in events] == ["conversation", "tool", "tool", None, "done"]
    assert events[1][1] == {"call_id": "c1", "name": "query_order", "status": "running", "ok": None}
    assert events[2][1] == {"call_id": "c1", "name": "query_order", "status": "done", "ok": True}
    assert events[3][1] == {"delta": "Shipped."}


def test_continue_conversation(make_env):
    env = make_env(
        responses=[
            [AIMessageChunk(content="First answer")],
            [AIMessageChunk(content="Second answer")],
        ]
    )
    _post(env.client, message="My order is 1001")
    response = _post(env.client, message="Where is it?", conversation_id=1)
    assert response.status_code == 200
    assert parse_sse(response.text)[0] == ("conversation", {"conversation_id": 1})
    second_input = " ".join(str(m.content) for m in env.model.seen_inputs[1])
    assert "My order is 1001" in second_input
    assert "First answer" in second_input


def test_unknown_conversation_404(env):
    response = _post(env.client, conversation_id=99)
    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found."
    assert env.model.seen_inputs == []


def test_other_users_conversation_404(env):
    _post(env.client, user_id="u1")
    response = _post(env.client, conversation_id=1, user_id="u2")
    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found."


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
    env = make_env(fail_on_call=0)
    response = _post(env.client)
    events = parse_sse(response.text)
    assert events[0] == ("conversation", {"conversation_id": 1})
    assert events[-1] == ("error", {"error": ERROR_TEXT})
    assert all(event != "done" for event, _ in events)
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
    assert env.model.seen_inputs == []


class StubPipeline:
    min_rerank_score = 0.3

    async def run(self, question, *, product_category=None, **kw):
        items = [
            Evidence(7, "Delivery", "How much does shipping cost?", "Free over $50.", "faq", "text", "general", 1.0, 0.9),
            Evidence(8, "Returns", "Can I return it?", "Within 30 days.", "faq", "text", "general", 0.5, 0.4),
        ]
        return PipelineResult(question, question, question, "hybrid_rerank", "sufficient", items, 0.9)


def test_chat_stream_emits_citations_event(make_env):
    env = make_env(
        responses=[
            tool_call_chunks("c1", "query_faq", '{"question": "How much is shipping?"}'),
            [AIMessageChunk(content="Shipping is free over $50 [1].")],
        ],
        knowledge=StubPipeline(),
    )
    events = parse_sse(_post(env.client).text)
    assert [e for e, _ in events] == ["conversation", "tool", "tool", None, "citations", "done"]
    assert events[4][1] == {
        "citations": [
            {"n": 1, "chunk_id": 7, "section_path": "Delivery", "question": "How much does shipping cost?"},
            {"n": 2, "chunk_id": 8, "section_path": "Returns", "question": "Can I return it?"},
        ]
    }


@pytest.mark.parametrize(("user_id", "found"), [("customer-a", True), ("u1", False)])
def test_request_user_id_drives_order_ownership(make_env, user_id, found):
    env = make_env(
        responses=[
            tool_call_chunks("c1", "query_order", '{"order_id": "1011"}'),
            [AIMessageChunk(content="Ok.")],
        ]
    )
    assert _post(env.client, user_id=user_id).status_code == 200

    async def tool_rows():
        async with env.session_factory() as session:
            stmt = select(Message).where(Message.role == "tool")
            return list((await session.execute(stmt)).scalars())

    rows = asyncio.run(tool_rows())
    assert json.loads(rows[0].content)["found"] is found
