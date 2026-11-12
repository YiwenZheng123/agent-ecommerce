from app.db.enums import ConversationStatus
from app.repositories.conversations import ConversationRepository


async def test_create_and_get_owned(session_factory):
    repo = ConversationRepository(session_factory)
    conversation_id = await repo.create("alice")

    assert await repo.get_owned(conversation_id, "alice") == conversation_id
    assert await repo.get_owned(conversation_id, "bob") is None
    assert await repo.get_owned(conversation_id + 999, "alice") is None
    assert await repo.get_status(conversation_id) == ConversationStatus.in_progress
