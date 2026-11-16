import threading

import pytest

from app.knowledge.reranker import BgeReranker, RerankerUnavailableError
from app.knowledge.vector_store import KnowledgeUnavailableError
from tests.knowledge.fakes import FakeReranker


class _StubModel:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.kwargs: dict = {}

    def compute_score(self, pairs, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.result


def _reranker(model) -> BgeReranker:
    r = BgeReranker.__new__(BgeReranker)  # skip loading the real model
    r._batch_size, r._max_length = 32, 512
    r._lock = threading.Lock()
    r._model = model
    return r


def test_bge_reranker_missing_dir(tmp_path):
    with pytest.raises(FileNotFoundError, match="make kb-model"):
        BgeReranker(str(tmp_path / "nope"), "cuda", str(tmp_path))


def test_bge_reranker_wraps_errors():
    r = _reranker(_StubModel(error=RuntimeError("CUDA out of memory")))
    with pytest.raises(RerankerUnavailableError, match="CUDA out of memory"):
        r.score("q", ["a", "b"])


def test_reranker_error_is_not_a_knowledge_unavailable_error():
    assert not issubclass(RerankerUnavailableError, KnowledgeUnavailableError)


def test_single_passage_returns_list():
    model = _StubModel(result=0.42)  # FlagEmbedding returns a bare float for one pair
    assert _reranker(model).score("q", ["a"]) == [0.42]
    assert model.kwargs["normalize"] is True


def test_empty_passages_returns_empty_without_model_call():
    assert _reranker(_StubModel(error=RuntimeError("must not be called"))).score("q", []) == []


def test_batch_scores_are_floats_in_order():
    assert _reranker(_StubModel(result=[0.1, 0.9])).score("q", ["a", "b"]) == [0.1, 0.9]


def test_fake_reranker_orders_by_overlap():
    fake = FakeReranker()
    scores = fake.score("postage cost", ["We accept PayPal.", "Postage cost is 5 dollars.", "Postage is free."])
    assert scores[1] > scores[2] > scores[0]
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert fake.score("q", []) == []


def test_fake_reranker_fail():
    with pytest.raises(RerankerUnavailableError):
        FakeReranker(fail=True).score("q", ["a"])
