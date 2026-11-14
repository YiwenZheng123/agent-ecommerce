import threading
import time

from app.knowledge.embedder import BgeM3Embedder


class _ReentrancyDetector:
    """Stands in for BGEM3FlagModel: records whether two encodes ever overlapped."""

    def __init__(self) -> None:
        self.active = 0
        self.overlapped = False
        self._guard = threading.Lock()

    def encode(self, texts, batch_size, max_length):
        with self._guard:
            self.active += 1
            self.overlapped |= self.active > 1
        time.sleep(0.05)
        with self._guard:
            self.active -= 1
        return {"dense_vecs": [[0.0] * 4 for _ in texts]}


def test_encode_is_serialised_across_threads():
    emb = BgeM3Embedder.__new__(BgeM3Embedder)  # skip loading the real model
    emb._batch_size, emb._max_length = 32, 512
    emb._model = _ReentrancyDetector()
    emb._lock = threading.Lock()  # set by __init__ in production
    threads = [threading.Thread(target=emb.encode, args=(["a", "b"],)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not emb._model.overlapped
