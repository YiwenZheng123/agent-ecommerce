from app.repositories.faq import FaqRepository


async def test_search_hits_return_policy(seeded_session_factory):
    items = await FaqRepository(seeded_session_factory).search("return", 10)
    assert len(items) >= 1


async def test_search_misses_postage(seeded_session_factory):
    assert await FaqRepository(seeded_session_factory).search("postage", 10) == []


async def test_search_case_insensitive(seeded_session_factory):
    repo = FaqRepository(seeded_session_factory)
    assert await repo.search("RETURN", 10) == await repo.search("return", 10)


async def test_search_respects_limit(seeded_session_factory):
    assert len(await FaqRepository(seeded_session_factory).search("the", 2)) == 2
