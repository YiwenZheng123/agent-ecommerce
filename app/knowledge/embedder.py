"""Text embedding: the Embedder protocol and the in-process BGE-M3 implementation."""

import os
import threading
from pathlib import Path
from typing import Protocol


class Embedder(Protocol):
    dim: int

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Return one L2-normalised vector per text (synchronous)."""
        ...


class BgeM3Embedder:
    dim = 1024

    def __init__(
        self,
        model_dir: str,
        device: str,
        hf_home: str,
        batch_size: int = 32,
        max_length: int = 512,
    ) -> None:
        if not Path(model_dir).is_dir():
            raise FileNotFoundError(f"Run `make kb-model` first: model directory not found: {model_dir}")
        # Must be set before FlagEmbedding / transformers are imported.
        os.environ.setdefault("HF_HOME", hf_home)
        from FlagEmbedding import BGEM3FlagModel

        self._batch_size = batch_size
        self._max_length = max_length
        # One model shared by request handlers, /api/kb tasks and mining, all calling encode() from worker
        # threads (asyncio.to_thread): serialise the calls rather than run concurrent GPU passes on one model.
        self._lock = threading.Lock()
        self._model = BGEM3FlagModel(
            model_dir, use_fp16=True, devices=[device if device != "cuda" else "cuda:0"]
        )

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            out = self._model.encode(texts, batch_size=self._batch_size, max_length=self._max_length)
        return [[float(x) for x in vec] for vec in out["dense_vecs"]]
