from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import update

from app.db.enums import ConversationStatus
from app.db.models import Conversation
from app.repositories.conversations import Anchors, ConversationRepository
from app.repositories.messages import MessageRepository


async def test_create_and_get_owned(session_factory):
    repo = ConversationRepository(session_factory)
    conversation_id = await repo.create("alice")

    assert await repo.get_owned(conversation_id, "alice") == conversation_id
    assert await repo.get_owned(conversation_id, "bob") is None
    assert await repo.get_owned(conversation_id + 999, "alice") is None
    assert await repo.get_status(conversation_id) == ConversationStatus.in_progress


async def test_anchors_default_zero(session_factory):
    repo = ConversationRepository(session_factory)
    conversation_id = await repo.create("alice")

    assert await repo.get_anchors(conversation_id) == Anchors(summary=None, summary_upto=0, layer1_from=0)


async def test_set_layer1_from_never_moves_back(session_factory):
    repo = ConversationRepository(session_factory)
    conversation_id = await repo.create("alice")

    await repo.set_layer1_from(conversation_id, 50)
    await repo.set_layer1_from(conversation_id, 30)
    assert (await repo.get_anchors(conversation_id)).layer1_from == 50
    await repo.set_layer1_from(conversation_id, 70)
    assert (await repo.get_anchors(conversation_id)).layer1_from == 70


async def test_list_for_user_orders_previews_and_marks(session_factory):
    repo = ConversationRepository(session_factory)
    messages = MessageRepository(session_factory)
    old = await repo.create("alice")
    new = await repo.create("alice")
    other = await repo.create("bob")
    await messages.append_turn(old, [HumanMessage(content="short question"), AIMessage(content="answer")])
    await messages.append_turn(new, [HumanMessage(content="长" * 60), AIMessage(content="answer")])
    await messages.append_turn(other, [HumanMessage(content="secret")])
    async with session_factory() as session:
        await session.execute(update(Conversation).where(Conversation.id == old).values(summary_upto_msg_id=2))
        await session.execute(update(Conversation).where(Conversation.id == new).values(updated_at=datetime(2030, 1, 1)))
        await session.commit()

    rows = await repo.list_for_user("alice")

    assert [r["conversation_id"] for r in rows] == [new, old]
    assert rows[0]["preview"] == "长" * 40
    assert rows[1]["preview"] == "short question"
    assert [r["summarized"] for r in rows] == [False, True]
    assert set(rows[0]) == {"conversation_id", "created_at", "updated_at", "preview", "summarized"}
