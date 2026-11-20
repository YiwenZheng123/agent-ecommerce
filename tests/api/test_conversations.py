from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from sqlalchemy import update
from sqlalchemy.exc import OperationalError

from app.api.deps import get_conversation_repository
from app.db.models import Conversation, Message
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository


async def _seed(session_factory, user_id: str, first: str) -> int:
    conversation_id = await ConversationRepository(session_factory).create(user_id)
    await MessageRepository(session_factory).append_turn(
        conversation_id, [HumanMessage(content=first), AIMessage(content="reply to " + first)]
    )
    return conversation_id


async def test_list_only_own_newest_first(env):
    old = await _seed(env.session_factory, "alice", "first")
    new = await _seed(env.session_factory, "alice", "second")
    await _seed(env.session_factory, "bob", "secret")
    async with env.session_factory() as session:
        await session.execute(update(Conversation).where(Conversation.id == new).values(updated_at=datetime(2030, 1, 1)))
        await session.commit()

    response = env.client.get("/api/conversations", params={"user_id": "alice"})

    assert response.status_code == 200
    assert [c["conversation_id"] for c in response.json()] == [new, old]


async def test_list_preview_and_summarized_flag(env):
    plain = await _seed(env.session_factory, "alice", "x" * 60)
    summarized = await _seed(env.session_factory, "alice", "hello")
    async with env.session_factory() as session:
        await session.execute(update(Conversation).where(Conversation.id == summarized).values(summary_upto_msg_id=2))
        await session.commit()

    items = {c["conversation_id"]: c for c in env.client.get("/api/conversations", params={"user_id": "alice"}).json()}

    assert items[plain]["preview"] == "x" * 40
    assert items[plain]["summarized"] is False
    assert items[summarized]["preview"] == "hello"
    assert items[summarized]["summarized"] is True
    assert set(items[plain]) == {"conversation_id", "created_at", "updated_at", "preview", "summarized"}


async def test_messages_returns_transcript_only(env):
    conversation_id = await _seed(env.session_factory, "alice", "where is my order")
    async with env.session_factory() as session:
        session.add_all(
            [
                Message(conversation_id=conversation_id, role="assistant", content=None, tool_calls=[{"id": "c", "name": "t", "args": {}}]),
                Message(conversation_id=conversation_id, role="tool", content="{}", tool_call_id="c"),
            ]
        )
        await session.commit()
    await MessageRepository(env.session_factory).append_turn(
        conversation_id, [HumanMessage(content="thanks"), AIMessage(content="welcome")]
    )

    response = env.client.get(f"/api/conversations/{conversation_id}/messages", params={"user_id": "alice"})

    assert response.status_code == 200
    body = response.json()
    assert [(m["role"], m["content"]) for m in body] == [
        ("user", "where is my order"),
        ("assistant", "reply to where is my order"),
        ("user", "thanks"),
        ("assistant", "welcome"),
    ]
    assert set(body[0]) == {"id", "role", "content", "created_at"}
    assert [m["id"] for m in body] == sorted(m["id"] for m in body)


async def test_messages_of_other_user_404(env):
    conversation_id = await _seed(env.session_factory, "alice", "private")

    assert env.client.get(f"/api/conversations/{conversation_id}/messages", params={"user_id": "bob"}).status_code == 404
    assert env.client.get("/api/conversations/9999/messages", params={"user_id": "alice"}).status_code == 404


def test_missing_user_id_422(env):
    assert env.client.get("/api/conversations").status_code == 422
    assert env.client.get("/api/conversations/1/messages").status_code == 422
    assert env.client.get("/api/conversations", params={"user_id": ""}).status_code == 422


def test_whitespace_or_overlong_user_id_422(env):
    """Same rule as the chat / ticket requests: stripped, 1..64 chars."""
    assert env.client.get("/api/conversations", params={"user_id": "   "}).status_code == 422
    assert env.client.get("/api/conversations/1/messages", params={"user_id": " \t "}).status_code == 422
    assert env.client.get("/api/conversations", params={"user_id": "x" * 65}).status_code == 422


async def test_user_id_stripped_before_lookup(env):
    conversation_id = await _seed(env.session_factory, "alice", "hello")
    listed = env.client.get("/api/conversations", params={"user_id": "  alice  "})
    assert [c["conversation_id"] for c in listed.json()] == [conversation_id]
    got = env.client.get(f"/api/conversations/{conversation_id}/messages", params={"user_id": " alice "})
    assert got.status_code == 200


def test_database_unavailable_503(env):
    class Down:
        async def list_for_user(self, user_id):
            raise OperationalError("select", {}, Exception("db down"))

        async def get_owned(self, conversation_id, user_id):
            raise OperationalError("select", {}, Exception("db down"))

    env.client.app.dependency_overrides[get_conversation_repository] = lambda: Down()

    assert env.client.get("/api/conversations", params={"user_id": "alice"}).status_code == 503
    assert env.client.get("/api/conversations/1/messages", params={"user_id": "alice"}).status_code == 503
