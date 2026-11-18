from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    llm_api_key: SecretStr
    llm_temperature: float = 0.3
    llm_timeout: float = 60
    llm_structured_output_method: Literal[
        "function_calling", "json_schema", "json_mode"
    ] = "function_calling"
    llm_extra_body: dict[str, Any] | None = None
    history_token_budget: int = Field(default=2000, gt=0)
    shop_name: str = "Acme Store"
    agent_name: str = "Ava"
    database_url: str = (
        "mysql+aiomysql://cs:cs@127.0.0.1:3307/customer_service?charset=utf8mb4"
    )
    tool_timeout_seconds: float = Field(default=5, gt=0)
    tool_max_retries: int = Field(default=2, ge=0)
    tool_max_results: int = Field(default=10, ge=1)
    tool_max_calls_per_turn: int = Field(default=3, ge=1)
    milvus_uri: str = "http://127.0.0.1:19531"
    milvus_collection: str = "knowledge"
    embedding_model_name: str = "BAAI/bge-m3"
    embedding_model_dir: str = "F:/models/bge-m3"
    embedding_device: str = "cuda"
    hf_home: str = "F:/caches/huggingface"
    kb_docs_dir: str = "data/kb"
    kb_chunk_max_chars: int = Field(default=400, gt=0)
    kb_chunk_overlap_chars: int = Field(default=80, ge=0)
    kb_top_k: int = Field(default=5, gt=0)
    kb_min_score: float = Field(default=0.45, ge=0, le=1)
    kb_vectorize_batch: int = Field(default=32, gt=0)
    kb_mine_batch_size: int = Field(default=10, gt=0)
    kb_dedup_threshold: float = Field(default=0.89, ge=0, le=1)
    kb_preload: bool = True
    kb_dense_top_k: int = Field(default=50, gt=0)
    kb_sparse_top_k: int = Field(default=50, gt=0)
    kb_rrf_k: int = Field(default=60, gt=0)
    kb_fusion_top_k: int = Field(default=50, gt=0)
    kb_rerank_top_k: int = Field(default=10, gt=0)
    kb_rerank_min_score: float = Field(default=0.05, ge=0, le=1)
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"
    reranker_model_dir: str = "F:/models/bge-reranker-v2-m3"
    kb_synonyms_file: str = "data/kb/synonyms.json"
    kb_tool_timeout_seconds: float = Field(default=20, gt=0)
    kb_rewrite_timeout_seconds: float = Field(default=5, gt=0)
    kb_self_check_timeout_seconds: float = Field(default=10, gt=0)
    judge_model: str | None = None
    checkpoint_db_path: str = "data/checkpoints.sqlite"
    agent_max_steps: int = Field(default=5, ge=1)
    agent_token_budget: int = Field(default=8000, gt=0)
    intent_timeout_seconds: float = Field(default=8, gt=0)
    intent_min_confidence: float = Field(default=0.6, ge=0, le=1)
    intent_cascade_enabled: bool = False
    intent_small_model: str | None = None
    intent_escalate_confidence: float = Field(default=0.8, ge=0, le=1)
    resolve_timeout_seconds: float = Field(default=8, gt=0)
    resolve_history_turns: int = Field(default=3, ge=1)
    expand_timeout_seconds: float = Field(default=8, gt=0)
    expand_query_count: int = Field(default=3, ge=1)

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
