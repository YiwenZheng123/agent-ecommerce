import pytest
from pydantic import ValidationError

from app.core.config import Settings

ENV_VARS = [
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_API_KEY",
    "LLM_TEMPERATURE",
    "LLM_TIMEOUT",
    "LLM_STRUCTURED_OUTPUT_METHOD",
    "HISTORY_TOKEN_BUDGET",
    "SHOP_NAME",
    "AGENT_NAME",
    "LLM_EXTRA_BODY",
    "DATABASE_URL",
    "TOOL_TIMEOUT_SECONDS",
    "TOOL_MAX_RETRIES",
    "TOOL_MAX_RESULTS",
    "TOOL_MAX_CALLS_PER_TURN",
    "MILVUS_URI",
    "MILVUS_COLLECTION",
    "EMBEDDING_MODEL_NAME",
    "EMBEDDING_MODEL_DIR",
    "EMBEDDING_DEVICE",
    "HF_HOME",
    "KB_DOCS_DIR",
    "KB_CHUNK_MAX_CHARS",
    "KB_CHUNK_OVERLAP_CHARS",
    "KB_TOP_K",
    "KB_MIN_SCORE",
    "KB_VECTORIZE_BATCH",
    "KB_MINE_BATCH_SIZE",
    "KB_DEDUP_THRESHOLD",
    "KB_PRELOAD",
    "KB_DENSE_TOP_K",
    "KB_SPARSE_TOP_K",
    "KB_RRF_K",
    "KB_FUSION_TOP_K",
    "KB_RERANK_TOP_K",
    "RERANK_TOP_K",
    "MAX_AGENT_STEPS",
    "HISTORY_TOKEN_BUDGET",
    "KB_RERANK_MIN_SCORE",
    "RERANKER_MODEL_NAME",
    "RERANKER_MODEL_DIR",
    "KB_SYNONYMS_FILE",
    "KB_TOOL_TIMEOUT_SECONDS",
    "JUDGE_MODEL",
    "CHECKPOINT_DB_PATH",
    "AGENT_MAX_STEPS",
    "AGENT_TOKEN_BUDGET",
    "INTENT_TIMEOUT_SECONDS",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults_with_only_api_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    s = Settings(_env_file=None)
    assert s.llm_base_url == "https://api.deepseek.com"
    assert s.llm_model == "deepseek-chat"
    assert s.history_token_budget is None
    assert s.llm_structured_output_method == "function_calling"
    assert s.llm_api_key.get_secret_value() == "sk-test"


def test_missing_api_key_raises():
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    monkeypatch.setenv("HISTORY_TOKEN_BUDGET", "500")
    s = Settings(_env_file=None)
    assert s.llm_model == "gpt-4o"
    assert s.history_token_budget == 500


def test_api_key_not_in_repr(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    s = Settings(_env_file=None)
    assert "sk-test" not in repr(s)


def test_extra_body_default_none(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    assert Settings(_env_file=None).llm_extra_body is None


def test_extra_body_parsed_from_json_env(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_EXTRA_BODY", '{"thinking": {"type": "disabled"}}')
    s = Settings(_env_file=None)
    assert s.llm_extra_body == {"thinking": {"type": "disabled"}}


def test_tool_and_db_defaults():
    s = Settings(llm_api_key="k", _env_file=None)
    assert s.database_url == (
        "mysql+aiomysql://cs:cs@127.0.0.1:3307/customer_service?charset=utf8mb4"
    )
    assert s.tool_timeout_seconds == 5
    assert s.tool_max_retries == 2
    assert s.tool_max_results == 10
    assert s.tool_max_calls_per_turn == 3


def test_tool_settings_validation(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("TOOL_MAX_RESULTS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_kb_defaults():
    s = Settings(llm_api_key="k", _env_file=None)
    assert s.milvus_uri == "http://127.0.0.1:19531"
    assert s.milvus_collection == "knowledge"
    assert s.embedding_model_name == "BAAI/bge-m3"
    assert s.embedding_model_dir == "F:/models/bge-m3"
    assert s.embedding_device == "cuda"
    assert s.hf_home == "F:/caches/huggingface"
    assert s.kb_docs_dir == "data/kb"
    assert s.kb_chunk_max_chars == 400
    assert s.kb_chunk_overlap_chars == 80
    assert s.kb_top_k == 5
    assert s.kb_min_score == 0.45
    assert s.kb_vectorize_batch == 32
    assert s.kb_mine_batch_size == 10
    assert s.kb_dedup_threshold == 0.89
    assert s.kb_preload is True


def test_kb_top_k_must_be_positive():
    with pytest.raises(ValidationError):
        Settings(llm_api_key="k", kb_top_k=0, _env_file=None)


def test_kb_min_score_range():
    with pytest.raises(ValidationError):
        Settings(llm_api_key="k", kb_min_score=1.5, _env_file=None)


def test_ch04_defaults():
    s = Settings(llm_api_key="k", _env_file=None)
    assert s.kb_dense_top_k == 50
    assert s.kb_sparse_top_k == 50
    assert s.kb_rrf_k == 60
    assert s.kb_fusion_top_k == 50
    assert s.rerank_top_k == 10
    assert s.kb_rerank_min_score == 0.05
    assert s.reranker_model_name == "BAAI/bge-reranker-v2-m3"
    assert s.reranker_model_dir == "F:/models/bge-reranker-v2-m3"
    assert s.kb_synonyms_file == "data/kb/synonyms.json"
    assert s.kb_tool_timeout_seconds == 20
    assert s.kb_rewrite_timeout_seconds == 5
    assert s.kb_self_check_timeout_seconds == 10
    assert s.judge_model is None


def test_ch04_bounds(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("KB_RERANK_MIN_SCORE", "1.5")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
    monkeypatch.delenv("KB_RERANK_MIN_SCORE")
    monkeypatch.setenv("RERANK_TOP_K", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
    monkeypatch.delenv("RERANK_TOP_K")
    for name in ("KB_REWRITE_TIMEOUT_SECONDS", "KB_SELF_CHECK_TIMEOUT_SECONDS"):
        monkeypatch.setenv(name, "0")
        with pytest.raises(ValidationError):
            Settings(_env_file=None)
        monkeypatch.delenv(name)


def test_ch05_defaults():
    s = Settings(llm_api_key="k", _env_file=None)
    assert s.checkpoint_db_path == "data/checkpoints.sqlite"
    assert s.max_agent_steps == 5
    assert s.agent_token_budget is None
    assert s.intent_timeout_seconds == 8


def test_ch05_bounds(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    for name in ("MAX_AGENT_STEPS", "AGENT_TOKEN_BUDGET", "INTENT_TIMEOUT_SECONDS"):
        monkeypatch.setenv(name, "0")
        with pytest.raises(ValidationError):
            Settings(_env_file=None)
        monkeypatch.delenv(name)


@pytest.mark.parametrize(
    ("env_name", "field", "value"),
    [
        ("AGENT_MAX_STEPS", "max_agent_steps", 7),
        ("MAX_AGENT_STEPS", "max_agent_steps", 3),
        ("KB_RERANK_TOP_K", "rerank_top_k", 4),
        ("RERANK_TOP_K", "rerank_top_k", 6),
    ],
)
def test_new_names_and_legacy_aliases(monkeypatch, env_name, field, value):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv(env_name, str(value))
    assert getattr(Settings(_env_file=None), field) == value


def test_ch07_defaults():
    s = Settings(llm_api_key="k", _env_file=None)
    assert (s.model_context_window, s.max_output_tokens, s.max_user_input_tokens) == (64000, 2000, 2000)
    assert (s.tool_result_max_tokens, s.history_target_turns) == (1200, 20)
    assert (s.system_prompt_tokens_est, s.evidence_tokens_per_item) == (2500, 250)
    assert (s.summary_inject_max_tokens, s.summary_inject_segments) == (600, 3)
    assert s.safety_margin_tokens == 950
    assert s.token_chars_per_token == 3.0
    assert (s.layer2_reply_chars, s.layer2_tool_inline_tokens) == (60, 80)
    assert (s.summary_max_chars, s.summary_timeout_seconds) == (800, 20)
    assert s.summary_model is None
    assert s.agent_token_budget is None
    assert s.history_token_budget is None


def test_demo_config_fields(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    for name, value in {
        "MODEL_CONTEXT_WINDOW": "18000",
        "MAX_OUTPUT_TOKENS": "2000",
        "MAX_USER_INPUT_TOKENS": "2000",
        "MAX_AGENT_STEPS": "3",
        "TOOL_RESULT_MAX_TOKENS": "1200",
        "RERANK_TOP_K": "5",
    }.items():
        monkeypatch.setenv(name, value)
    s = Settings(_env_file=None)
    assert s.model_context_window == 18000
    assert s.max_output_tokens == 2000
    assert s.max_user_input_tokens == 2000
    assert s.max_agent_steps == 3
    assert s.tool_result_max_tokens == 1200
    assert s.rerank_top_k == 5


def test_history_token_budget_deprecated_warning(monkeypatch, caplog):
    from app.core.config import get_settings

    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("HISTORY_TOKEN_BUDGET", "500")
    get_settings.cache_clear()
    try:
        with caplog.at_level("WARNING"):
            assert get_settings().history_token_budget == 500
        assert "HISTORY_TOKEN_BUDGET 已废弃" in caplog.text
    finally:
        get_settings.cache_clear()


def test_kb_rerank_min_score_deprecated_warning(monkeypatch, caplog):
    from app.core.config import get_settings

    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("KB_RERANK_MIN_SCORE", "0.2")
    get_settings.cache_clear()
    try:
        with caplog.at_level("WARNING"):
            assert get_settings().kb_rerank_min_score == 0.2
        assert "KB_RERANK_MIN_SCORE is deprecated" in caplog.text
    finally:
        get_settings.cache_clear()


def test_evidence_defaults_are_the_calibrated_policy(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    s = Settings(_env_file=None)
    assert (s.kb_evidence_w_top1, s.kb_evidence_w_count, s.kb_evidence_w_margin, s.kb_evidence_w_key) == (0.7, 0.2, 0, 0.1)
    assert s.kb_evidence_min_item_score == 0.05 and s.kb_evidence_min_confidence == 0.2


def test_evidence_weights_not_summing_to_one_fail_at_startup(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    with pytest.raises(ValidationError, match="must sum to 1"):
        Settings(_env_file=None, kb_evidence_w_top1=0.5)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, kb_evidence_w_top1=1.5, kb_evidence_w_count=-0.5)
