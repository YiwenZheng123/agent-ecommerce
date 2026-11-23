import logging
from functools import lru_cache
from typing import Any, Literal

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


logger = logging.getLogger(__name__)

_DEFAULT_KB_RERANK_MIN_SCORE = 0.05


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
    history_token_budget: int | None = Field(default=None, gt=0)  # deprecated since ch07
    log_dir: str = "log"  # directory of the rotating app.log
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
    rerank_top_k: int = Field(default=10, gt=0, validation_alias=AliasChoices("RERANK_TOP_K", "KB_RERANK_TOP_K"))
    kb_rerank_min_score: float = Field(default=_DEFAULT_KB_RERANK_MIN_SCORE, ge=0, le=1)
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"
    reranker_model_dir: str = "F:/models/bge-reranker-v2-m3"
    kb_synonyms_file: str = "data/kb/synonyms.json"
    kb_tool_timeout_seconds: float = Field(default=20, gt=0)
    kb_rewrite_timeout_seconds: float = Field(default=5, gt=0)
    kb_self_check_timeout_seconds: float = Field(default=10, gt=0)
    judge_model: str | None = None
    checkpoint_db_path: str = "data/checkpoints.sqlite"
    max_agent_steps: int = Field(
        default=5, ge=1, validation_alias=AliasChoices("MAX_AGENT_STEPS", "AGENT_MAX_STEPS")
    )
    # None = derived as max_agent_steps * model_context_window where the budget is consumed.
    agent_token_budget: int | None = Field(default=None, gt=0)
    intent_timeout_seconds: float = Field(default=8, gt=0)
    intent_min_confidence: float = Field(default=0.6, ge=0, le=1)
    intent_cascade_enabled: bool = False
    intent_small_model: str | None = None
    intent_escalate_confidence: float = Field(default=0.8, ge=0, le=1)
    resolve_timeout_seconds: float = Field(default=8, gt=0)
    resolve_history_turns: int = Field(default=3, ge=1)
    expand_timeout_seconds: float = Field(default=8, gt=0)
    expand_query_count: int = Field(default=3, ge=1)

    # ch07 context layers: budget derived from the model window
    model_context_window: int = Field(default=64000, gt=0)
    max_output_tokens: int = Field(default=2000, gt=0)
    max_user_input_tokens: int = Field(default=2000, gt=0)
    tool_result_max_tokens: int = Field(default=1200, gt=0)
    history_target_turns: int = Field(default=20, ge=1)
    system_prompt_tokens_est: int = Field(default=2500, ge=0)
    evidence_tokens_per_item: int = Field(default=250, ge=0)
    summary_inject_max_tokens: int = Field(default=600, ge=0)
    summary_inject_segments: int = Field(default=3, ge=1)
    safety_margin_tokens: int = Field(default=950, ge=0)
    token_chars_per_token: float = Field(default=3.0, gt=0)
    layer2_reply_chars: int = Field(default=60, ge=1)
    layer2_tool_inline_tokens: int = Field(default=80, ge=0)
    summary_max_chars: int = Field(default=800, ge=1)
    summary_timeout_seconds: float = Field(default=20, gt=0)
    summary_model: str | None = None

    # ch09 multi-signal evidence confidence, calibrated 2026-11-23 on the ch04 eval set
    # (evals/reports/confidence-20261123-145743.md; legacy-equivalent is 1/0/0/0, floor 0, threshold 0.05)
    kb_evidence_w_top1: float = Field(default=0.7, ge=0, le=1)
    kb_evidence_w_count: float = Field(default=0.2, ge=0, le=1)
    kb_evidence_w_margin: float = Field(default=0.0, ge=0, le=1)
    kb_evidence_w_key: float = Field(default=0.1, ge=0, le=1)
    kb_evidence_min_item_score: float = Field(default=0.05, ge=0, le=1)
    kb_evidence_min_confidence: float = Field(default=0.2, ge=0, le=1)
    kb_snapshot_top_n: int = Field(default=5, gt=0)

    # ch09 flywheel: normalize + dedup of thumbs-down questions
    flywheel_timeout_seconds: float = Field(default=20, gt=0)
    flywheel_candidates: int = Field(default=5, gt=0)

    # ch09 Langfuse tracing (self-hosted, docker-compose.langfuse.yml); empty keys = off
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "http://127.0.0.1:3100"

    @model_validator(mode="after")
    def _evidence_weights_sum_to_one(self) -> "Settings":
        total = self.kb_evidence_w_top1 + self.kb_evidence_w_count + self.kb_evidence_w_margin + self.kb_evidence_w_key
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"KB_EVIDENCE_W_* must sum to 1, got {total}")
        return self

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    if settings.history_token_budget is not None:
        logger.warning("HISTORY_TOKEN_BUDGET 已废弃，改由 MODEL_CONTEXT_WINDOW 派生的预算决定，该配置不再生效")
    if settings.kb_rerank_min_score != _DEFAULT_KB_RERANK_MIN_SCORE:
        logger.warning("KB_RERANK_MIN_SCORE is deprecated and no longer used by the pipeline, use KB_EVIDENCE_*")
    return settings
