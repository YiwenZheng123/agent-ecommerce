"""Download BAAI/bge-m3 and BAAI/bge-reranker-v2-m3 into the model dirs from settings (HF_HOME from settings). Run: `make kb-model`."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402


def main() -> None:
    settings = get_settings()
    os.environ.setdefault("HF_HOME", settings.hf_home)
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        settings.embedding_model_name,
        local_dir=settings.embedding_model_dir,
        allow_patterns=["*.json", "pytorch_model.bin", "*.pt", "sentencepiece.bpe.model", "1_Pooling/*"],
    )
    print(f"Model ready at {path}")

    # The reranker repo ships a single model.safetensors (no pytorch_model.bin), plus tokenizer files.
    path = snapshot_download(
        settings.reranker_model_name,
        local_dir=settings.reranker_model_dir,
        allow_patterns=["*.json", "model.safetensors", "sentencepiece.bpe.model"],
    )
    print(f"Reranker ready at {path}")


if __name__ == "__main__":
    main()
