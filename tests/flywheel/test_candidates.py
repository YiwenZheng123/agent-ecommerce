from app.flywheel.candidates import Candidate, CandidateFinder
from tests.knowledge.fakes import FakeEmbedder


def _rows():
    return [
        Candidate(1, "How do I reset my password?", "pending"),
        Candidate(2, "What is the delivery fee?", "pending"),
        Candidate(3, "Can I return an opened item?", "pending"),
    ]


async def test_find_orders_by_similarity():
    finder = CandidateFinder(FakeEmbedder(), top_k=2)
    got = await finder.find("what is the delivery fee", _rows())
    assert [c.id for c in got][0] == 2
    assert len(got) == 2


async def test_find_caches_vectors():
    embedder = FakeEmbedder()
    finder = CandidateFinder(embedder, top_k=3)
    rows = _rows()
    await finder.find("delivery fee", rows)
    embedded_after_first = sum(len(c) for c in embedder.calls)
    await finder.find("delivery fee", rows)
    # second call: the three row vectors are cached; only the query text is encoded again
    assert sum(len(c) for c in embedder.calls) - embedded_after_first == 1


async def test_find_reembeds_when_question_changes():
    embedder = FakeEmbedder()
    finder = CandidateFinder(embedder, top_k=3)
    await finder.find("q", _rows())
    n = sum(len(c) for c in embedder.calls)
    changed = [Candidate(1, "How do I change my password?", "pending")] + _rows()[1:]
    await finder.find("q", changed)
    assert sum(len(c) for c in embedder.calls) - n == 2  # query + the changed row


async def test_find_empty_rows():
    assert await CandidateFinder(FakeEmbedder(), top_k=3).find("x", []) == []
