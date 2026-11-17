"""Cross-encoder reranking: the Reranker protocol and the in-process bge-reranker-v2-m3 implementation."""

import os
import threading
from pathlib import Path
from typing import Protocol


class RerankerUnavailableError(Exception):
    """Inference failed. Deliberately not a KnowledgeUnavailableError: the registry must not retry it."""


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return one relevance score in 0-1 per passage, in order (synchronous)."""
        ...


class BgeReranker:
    def __init__(
        self,
        model_dir: str,
        device: str,
        hf_home: str,
        *,
        batch_size: int = 32,
        max_length: int = 512,
    ) -> None:
        if not Path(model_dir).is_dir():
            raise FileNotFoundError(f"Run `make kb-model` first: model directory not found: {model_dir}")
        # Must be set before FlagEmbedding / transformers are imported.
        os.environ.setdefault("HF_HOME", hf_home)
        from FlagEmbedding import FlagReranker

        self._batch_size = batch_size
        self._max_length = max_length
        # Shared across worker threads (asyncio.to_thread): serialise calls like BgeM3Embedder does.
        self._lock = threading.Lock()
        self._model = FlagReranker(model_dir, use_fp16=True, devices=[device if device != "cuda" else "cuda:0"])

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        pairs = [[query, p] for p in passages]
        try:
            with self._lock:
                out = self._model.compute_score(
                    pairs, normalize=True, batch_size=self._batch_size, max_length=self._max_length
                )
        except Exception as exc:
            raise RerankerUnavailableError(f"reranker inference failed: {exc}") from exc
        if not isinstance(out, (list, tuple)):  # FlagEmbedding returns a bare float for a single pair
            out = [out]
        return [float(x) for x in out]
