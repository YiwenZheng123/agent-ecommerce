# Ch04 RAG 进阶 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 `query_faq` 升级为「改写 → 同义词 → Milvus BM25 + dense hybrid_search RRF → bge-reranker-v2-m3 → 置信度闸门 → 首尾排布编号证据」的检索流水线，`ChatService` 按子问题自评、拒答入池、推引用，并配一套四策略对比的评估体系。

**Architecture:** 方案 C：主模型照常决定调不调 `query_faq`（入参改为问题原句 + 可选品类）；工具内调用独立的 `RetrievalPipeline`（评估脚本和 `/api/kb/search` 共用）；`ChatService` 在工具轮之后重编号、自评、按需追加拒答指示、把低置信度问题和消息在同一事务写库，并通过 SSE `citations` 事件把编号映射推给前端。

**Tech Stack:** Python 3.12、FastAPI、SQLAlchemy async、LangChain（`ChatOpenAI` + `with_structured_output`）、pymilvus 2.6（Milvus 2.6.22 Standalone）、FlagEmbedding（`BGEM3FlagModel`、`FlagReranker`）、MySQL 8.4、pytest。

**Spec:** `docs/superpowers/specs/2026-11-16-ch04-rag-advanced-design.md`（执行者必须同时读 spec；本计划引用它的章节号）

## Global Constraints

- 技术选型定死（spec §2）：Milvus 原生 BM25 + `hybrid_search` + `RRFRanker(k=60)`；分析器 `{"type": "english"}`；重排 `BAAI/bge-reranker-v2-m3`。走不通或矛盾时**停下来问用户**，不自行换方案。
- 全英文：知识库、问题、回复、prompt 全英文；不做中文。
- 不碰 C 盘：uv 缓存 `F:/caches/uv`、`HF_HOME=F:/caches/huggingface`、模型 `F:/models/...`、临时文件 `.scratch/`；跑 `uv` / `pytest` 前 `$env:TEMP='F:\caches\tmp'; $env:TMP='F:\caches\tmp'`。
- 用到 FastAPI / SQLAlchemy / LangChain / pymilvus / FlagEmbedding 的接口前先用 Context7 查最新文档，核对结果记进 `dev-notes/ch04.md`。
- 纯 Prompt / 数据类任务不写 TDD：改为拿标注样例或评估集跑一遍验证，结果记 dev-notes。
- 每个任务完成后追记 `dev-notes/ch04.md` 一段（用户关键原话 / 关键产出 / 用户拒绝或纠偏 / 翻车与返工），与任务代码同一个提交或紧随其后的 `docs:` 提交；不许收尾时一次性补。
- 提交信息末尾带 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`。
- 单测命令 `uv run pytest`（默认排除 `mysql` / `milvus` / `gpu` marker）；真后端 `make test-kb-real`。
- 前端（spec §10）不在本计划内：计划完成后单独以 Vibe Coding 方式做。本计划只交付它需要的后端（SSE `citations` 事件、`GET /api/kb/chunks/{id}`）。

## Review Focus

1. 一轮两次 `query_faq`：第二次的编号必须从第一次的最大 `n` 之后接着编，`citations` 事件与模型看到的 ToolMessage 编号逐条一致 → Task 10 `test_two_faq_calls_numbered_continuously`。
2. `ChatService` 证据不足的轮次被用户中断或上游失败 → 不能入池（与消息一起「失败不存」）→ Task 10 `test_aborted_refusal_turn_writes_no_pool_row`。
3. ch03 旧 schema 的 `knowledge` 集合还在（升级没跑 `kb-rebuild`）→ 检索报清楚的「请运行 make kb-rebuild」错误，`/health` 报 `unavailable`，不崩、不自动删 → Task 5 `test_outdated_collection_raises_schema_error`、Task 12 `test_health_unavailable_on_outdated_schema`。
4. reranker 故障（模型缺失 / CUDA 错）→ `query_faq` 返回 "temporarily unavailable"、不重试、不入池 → Task 9 `test_reranker_failure_is_not_retried`、Task 10 `test_tool_error_writes_no_pool_row`。
5. 模型给 `query_faq` 填了不在枚举里的品类、或者带引号的字符串 → 参数校验拒掉，绝不拼进 Milvus filter 表达式 → Task 7 `test_category_filter_rejects_unknown`、Task 9 `test_query_faq_rejects_unknown_category`。

---

## File Structure

| 文件 | 职责 |
|---|---|
| `app/core/config.py`（改） | ch04 配置项（spec §7.2） |
| `scripts/download_model.py`（改）、`Makefile`（改） | `kb-model` 一并下载 reranker；新 `eval-rag`、`eval-rewrite`、`eval-rag-cases` 目标 |
| `db/init/04_rag.sql`（新） | 用户 DDL 原文 + `knowledge_chunks` 加列 |
| `scripts/kb_init_db.py`（改） | 处理 03 + 04；缺列时 `ALTER` |
| `app/db/models.py`（改） | `KnowledgeChunk.product_category`、`LowConfidenceQuestion`、`FaithCase` |
| `app/knowledge/materials.py`、`chunker.py`、`types.py`、`ingest.py`、`service.py`（改） | 品类标注解析、`ChunkDraft.product_category`、入库写列 |
| `data/kb/product-guides.md`、`data/kb/synonyms.json`（新） | 数据 |
| `app/knowledge/vector_store.py`（改）、`vectorize.py`（改） | 新 schema、BM25 / dense / hybrid 搜索、带元数据 upsert |
| `app/knowledge/reranker.py`（新） | `Reranker` 协议 + `BgeReranker` |
| `app/knowledge/query.py`（新）、`app/prompts/rewrite.py`（新） | 同义词表、过滤表达式、改写器 |
| `app/knowledge/pipeline.py`（新） | `RetrievalPipeline`、四策略 |
| `app/knowledge/citations.py`（新） | 首尾排布、编号、重编号 |
| `app/tools/definitions/faq.py`、`app/tools/registry.py`（改） | 新契约、单工具超时、reranker 故障不重试 |
| `app/knowledge/self_check.py`（新）、`app/prompts/self_check.py`（新） | 自评 |
| `app/services/faq_turn.py`（新） | 工具轮之后的 FAQ 处理（重编号 → 自评 → 拒答指示 → 入池行），`ChatService` 与评估共用 |
| `app/services/chat_service.py`、`app/repositories/messages.py`、`app/core/sse.py`（改） | 接入上面；`Citations` 事件；入池与消息同事务 |
| `app/prompts/customer_service.py`（改） | 引用规则、拒答规则、负面知识 |
| `app/api/routes/kb.py`、`health.py`、`app/api/deps.py`、`app/main.py`（改） | 新接口、分路分数、预加载 reranker |
| `app/repositories/faith_cases.py`（新） | 台账 upsert |
| `evals/rag_cases.jsonl`、`evals/check_rag_cases.py`、`evals/rewrite_cases.jsonl`、`evals/run_rewrite_eval.py`、`evals/rag_metrics.py`、`evals/run_rag_eval.py`（新） | 评估集与跑分 |

---

### Task 1: 配置、reranker 模型下载与 GPU 冒烟

**Files:**
- Modify: `app/core/config.py`、`.env.example`、`scripts/download_model.py`、`Makefile`
- Test: `tests/core/test_config.py`

**Interfaces:**
- Produces: `Settings` 字段 `kb_dense_top_k: int = 50`、`kb_sparse_top_k: int = 50`、`kb_rrf_k: int = 60`、`kb_fusion_top_k: int = 50`、`kb_rerank_top_k: int = 10`、`kb_rerank_min_score: float = 0.3`（ge=0, le=1；Task 15 校准后改）、`reranker_model_name: str = "BAAI/bge-reranker-v2-m3"`、`reranker_model_dir: str = "F:/models/bge-reranker-v2-m3"`、`kb_synonyms_file: str = "data/kb/synonyms.json"`、`kb_tool_timeout_seconds: float = 20`（gt=0）、`judge_model: str | None = None`（`None` = 用 `llm_model`）。所有 `*_top_k` gt=0。

- [ ] **Step 1: 写失败测试** `test_ch04_defaults`：断言上述默认值逐一相等；`test_ch04_bounds`：`KB_RERANK_MIN_SCORE=1.5` 抛 `ValidationError`，`KB_RERANK_TOP_K=0` 抛 `ValidationError`。
- [ ] **Step 2: 运行** `uv run pytest tests/core/test_config.py -v`，期望新测试 FAIL。
- [ ] **Step 3: 实现** 字段；`.env.example` 加 `# Chapter 4` 段落，每项一行注释；`KB_TOP_K` / `KB_MIN_SCORE` 注释标 `deprecated (ch03 dense-only)`。
- [ ] **Step 4: 运行** 同上，PASS。
- [ ] **Step 5: 下载脚本** `download_model.py` 在 BGE-M3 之后下载 `reranker_model_name` 到 `reranker_model_dir`（先 Context7 / HF 页面确认仓库文件名；不能只取 `*.safetensors`，ch03 翻过车——先列仓库文件再定 `allow_patterns`）。`make kb-model` 帮助文字更新。
- [ ] **Step 6: GPU 冒烟（验证步骤）** 运行 `make kb-model`，再在 `.scratch/reranker_smoke.py` 里 `FlagReranker(dir, use_fp16=True, devices=["cuda:0"]).compute_score([["how much is postage", "Delivery charges are 4.99 USD"], ["how much is postage", "We accept PayPal"]], normalize=True)`。期望：第一分 > 第二分、两分都在 0–1、`torch.cuda.memory_allocated()` 显示在 GPU；记加载耗时与显存进 dev-notes。不兼容就停下来问用户。
- [ ] **Step 7: 提交** `feat: ch04 settings and reranker model download`；追记 dev-notes 任务 1。

### Task 2: DDL、ORM、`kb-init-db`

**Files:**
- Create: `db/init/04_rag.sql`
- Modify: `app/db/models.py`、`scripts/kb_init_db.py`、`Makefile`（`kb-init-db` 帮助文字）
- Test: `tests/db/test_models.py`、`tests/integration/test_mysql.py`

**Interfaces:**
- Produces: ORM `KnowledgeChunk.product_category: Mapped[str]`（`String(32)`，`server_default="general"`）；`LowConfidenceQuestion`（表 `low_confidence_questions`，字段同 DDL，`source` 为 `Enum("retrieval_low_conf","self_check","user_feedback")`）；`FaithCase`（表 `faith_cases`，`status` 为 `Enum("未解决","已解决","无需解决")`，`citations` 为 `JSON`）。SQLite 下索引名加表前缀（`idx_lcq_source`、`idx_fc_status` …，沿用 ch03 注释）。
- Produces: `scripts/kb_init_db.main(database_url=None) -> dict[str, list[str]]`，返回 `{"created": [...], "skipped": [...], "altered": [...]}`。

- [ ] **Step 1: `04_rag.sql`**：用户 DDL 原文（spec 附录 A.1/A.2，含用户的块注释，一字不改）+ 附录 A.3 的 `ALTER TABLE`。
- [ ] **Step 2: 写失败测试**（SQLite）`test_low_confidence_question_roundtrip`（插入一行 `source="self_check"`、`conversation_id` 指向已有会话，读回字段相等，`created_at` 非空）、`test_faith_case_defaults`（只给必填字段，读回 `status == "未解决"`、`seen_count == 1`、`strategy == "hybrid_rerank"`）、`test_knowledge_chunk_product_category_default`（不给品类，读回 `"general"`）。
- [ ] **Step 3: 运行** `uv run pytest tests/db -v`，FAIL。
- [ ] **Step 4: 实现** ORM。
- [ ] **Step 5: 运行** PASS；`uv run pytest` 全量仍绿。
- [ ] **Step 6: `kb_init_db` 扩展**：依次处理 `03_knowledge.sql`、`04_rag.sql` 的 `CREATE TABLE`（已存在跳过）；`ALTER TABLE knowledge_chunks` 只在 `information_schema.COLUMNS` 查不到 `product_category` 时执行，否则记 skipped。写 mysql 测试 `test_kb_init_db_idempotent`（`@pytest.mark.mysql`，用 ch03 的临时 schema fixture：先只建 03 的表，跑两次 `main()`，第一次 `altered == ["knowledge_chunks.product_category"]`、两张新表在 `created`，第二次全部 skipped）。
- [ ] **Step 7: 验证** `make db-up; make kb-init-db` 两次，输出符合预期；`make test-kb-real -k kb_init_db` PASS。
- [ ] **Step 8: 提交** `feat: ch04 tables, product_category column and kb-init-db upgrade`；dev-notes。

### Task 3: 品类标注解析与入库

**Files:**
- Modify: `app/knowledge/materials.py`、`app/knowledge/types.py`、`app/knowledge/chunker.py`、`app/knowledge/ingest.py`、`app/knowledge/service.py`、`scripts/kb_preview.py`
- Test: `tests/knowledge/test_kb_materials.py`、`tests/knowledge/test_chunker.py`、`tests/knowledge/test_ingest.py`

**Interfaces:**
- Produces: `types.PRODUCT_CATEGORIES: tuple[str, ...] = ("electronics", "apparel", "home", "beauty", "sports", "books", "general")`。
- Produces: `read_material(path) -> Material`，`@dataclass(frozen=True) Material(content_type: str, product_category: str, body: str)`。文件第 1 行 `<!-- content_type: X -->`（不变），第 2 行可选 `<!-- product_category: Y -->`，缺省 `general`；未知品类抛 `ValueError`。所有调用方（`service.py`、`kb_preview.py`、测试）改用属性。
- Produces: `ChunkDraft` 新增最后一个字段 `product_category: str = "general"`（带默认值，ch03 的位置参数构造不受影响）。
- Produces: `chunk_markdown(text, content_type, *, source, product_category="general", max_chars=400, overlap_chars=80)`：节正文第一个非空行是 `<!-- product_category: Y -->` 时，该节及其子节用 `Y`（被最近的覆盖），该行不进 `answer`。
- 挖掘出的 chunk 一律 `general`（`mining.repromote_kept` / promote 路径不变，靠默认值）。

- [ ] **Step 1: 写失败测试**：`test_read_material_product_category`（第 2 行 `apparel` → `material.product_category == "apparel"`；无第 2 行 → `general`；`<!-- product_category: toys -->` → `ValueError`）；`test_section_category_override`（文件级 `electronics`，`## Jeans` 下首行 `<!-- product_category: apparel -->`，其 `### Sizing` 子节也是 `apparel`，下一个 `##` 回到 `electronics`；注释行不出现在任何 `answer` 里）；`test_ingest_writes_product_category`（draft 带 `beauty` → 行的 `product_category == "beauty"`）。
- [ ] **Step 2: 运行** 相关测试 FAIL。
- [ ] **Step 3: 实现**；`ingest_drafts_in_session` 写 `product_category=d.product_category`。
- [ ] **Step 4: 运行** `uv run pytest tests/knowledge -v` 全绿（ch03 测试改用 `Material` 属性）。
- [ ] **Step 5: 提交** `feat: product_category tagging for knowledge materials`；dev-notes。

### Task 4: 新知识材料与同义词表（数据类任务，用样例验证代替 TDD）

**Files:**
- Create: `data/kb/product-guides.md`、`data/kb/synonyms.json`
- Modify: 现有 `data/kb/*.md` 只加第 2 行品类注释（`product-specs.md` → `electronics`，其余 `general`）
- Test: `tests/knowledge/test_kb_materials.py`

**Interfaces:**
- Produces: `synonyms.json` 格式 `{"groups": [["postage", "shipping fee", "delivery charge", "delivery fee", "carriage"], ...]}`，全小写，组内无重复，一个词只属于一组。

- [ ] **Step 1: 写 `product-guides.md`**（`<!-- content_type: spec -->` + 按品类分 `##` 节，每节首行品类注释），英文，覆盖六个品类、每品类 3–5 个 `mock_data._CATALOG` 里的商品，每个商品 2–4 个 `###` 问题节。必须出现的字面型号 / 规格词（spec §5.4）：`K8`、`M3`、`S2`、`20000mAh`、`7-in-1`、`SPF 50`、`28cm`、`750ml`、`6mm`、`Tablet Air 10`。事实只写规格和使用说明，不写价格 / 库存（这些由 `query_product` 管）。
- [ ] **Step 2: 写 `synonyms.json`**：覆盖运费、退货、退款、换货、保修、发票、支付、尺码、电池 / 续航、防水等口语说法，≥ 20 组。
- [ ] **Step 3: 写校验测试**（这是数据的自动化校验，不是 TDD）：`test_product_guides_names_in_catalog`（每个 `##` / `###` 里提到的商品名都在 `_CATALOG` 里，且节的品类与该商品目录品类一致）、`test_product_guides_has_model_tokens`（上面 10 个字面词都出现）、`test_synonyms_well_formed`（格式、小写、无跨组重复）。
- [ ] **Step 4: 运行** `uv run pytest tests/knowledge/test_kb_materials.py -v` PASS；`make kb-preview` 看块数，`uv run python scripts/kb_preview.py --show product-guides.md` 抽查切块：每个 `###` 一块、品类注释不在正文里。
- [ ] **Step 5: 提交** `feat: ch04 product guides and synonym groups`；dev-notes（记块数、各品类块数）。

### Task 5: Milvus 混合 schema 与搜索

**Files:**
- Modify: `app/knowledge/vector_store.py`、`app/knowledge/vectorize.py`、`tests/knowledge/fakes.py`
- Test: `tests/knowledge/test_vector_store_calls.py`、`tests/knowledge/test_vectorize.py`、`tests/integration/test_kb_real.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) VectorRow(id: int, vector: list[float], text: str, product_category: str, content_type: str)`。
- Produces: `class KnowledgeSchemaError(KnowledgeUnavailableError)`，消息含 `make kb-rebuild`。
- Produces: `VectorStore` 协议改为：`ensure_collection()`、`upsert(rows: list[VectorRow])`、`search_dense(vector, limit, expr=None) -> list[tuple[int, float]]`、`search_bm25(text, limit, expr=None) -> list[tuple[int, float]]`、`hybrid_search(vector, text, *, dense_limit, sparse_limit, limit, rrf_k, expr=None) -> list[tuple[int, float]]`、`delete(ids)`、`count()`、`drop()`。旧的 `search(vector, limit)` 删除，调用方（`retriever.py`、mining 去重若用到）随之改为 `search_dense`。
- Schema（spec §5.3）：`id` INT64 主键、`vector` FLOAT_VECTOR(dim) HNSW/COSINE（沿用参数）、`text` VARCHAR(max_length=8192, enable_analyzer=True, analyzer_params={"type": "english"})、`sparse` SPARSE_FLOAT_VECTOR（`Function(name="text_bm25", function_type=FunctionType.BM25, input_field_names=["text"], output_field_names=["sparse"])`，索引 `SPARSE_INVERTED_INDEX`/`BM25`，`{"bm25_k1": 1.2, "bm25_b": 0.75}`）、`product_category` VARCHAR(32)、`content_type` VARCHAR(32)。BM25 搜索参数 `{"metric_type": "BM25", "params": {"drop_ratio_search": 0.0}}`。全部读 `consistency_level="Strong"`。
- `ensure_collection`：集合已存在但 `describe_collection` 里没有 `sparse` 字段 → 抛 `KnowledgeSchemaError`（不删）。`search_*` / `hybrid_search` 在集合存在时同样先校验一次（结果缓存在实例上）。
- `FakeVectorStore`：dense 用余弦（沿用）；BM25 用小写 + 去掉末尾 `s` 的词重叠计数打分（只要能区分命中即可）；`hybrid_search` 在 Python 里按 RRF `1/(k+rank)` 融合两路；`expr` 只支持本项目生成的 `product_category in [...]` 形式（解析出列表做过滤）；`schema_outdated=True` 时抛 `KnowledgeSchemaError`。
- `vectorize_pending` 改为读 `product_category`、`content_type`，构造 `VectorRow(text=vector_text(...))`。

- [ ] **Step 0: Context7** 核对 `MilvusClient.create_schema` / `add_field(enable_analyzer, analyzer_params)` / `add_function` / `describe_collection` 返回结构 / `search(anns_field=..., data=[text])` / `hybrid_search(collection_name, reqs, ranker, limit, output_fields)`，记 dev-notes。
- [ ] **Step 1: 写失败测试（调用形状，假 client）**：沿用 `test_vector_store_calls.py` 的录制式假 client——`test_ensure_collection_schema`（新建集合时 schema 含 6 个字段、`text` 的 analyzer 是 `english`、有一个 BM25 function、两个索引）、`test_hybrid_search_requests`（两个 `AnnSearchRequest`：`vector`/COSINE/limit=50 与 `sparse`/BM25/limit=50，`expr` 两边相同，`RRFRanker(60)`，`limit=50`）、`test_outdated_collection_raises_schema_error`（describe 结果无 `sparse` → `KnowledgeSchemaError`，且没调 `drop_collection`）、`test_upsert_sends_metadata`。
- [ ] **Step 2: 写失败测试（fake）** `test_vectorize_writes_text_and_category`（fake store 收到的 `VectorRow` 带 `text == vector_text(...)` 与正确品类）。
- [ ] **Step 3: 运行** FAIL。
- [ ] **Step 4: 实现** store、fake、vectorize；`retriever.py` 改用 `search_dense`（Task 8 会替换它在线上的位置，这里只保持 ch03 测试绿）。
- [ ] **Step 5: 运行** `uv run pytest` 全绿。
- [ ] **Step 6: 真后端测试**（`@pytest.mark.milvus`，临时集合）：`test_bm25_lowercase_matches_model_token`（写入 text 含 `Mechanical Keyboard K8` 与另一条不含的行，`search_bm25("does the k8 keyboard support mac", 5)` 第一条是 K8 行）、`test_category_filter`（同样问法，`expr='product_category in ["apparel", "general"]'` 时 K8 行（electronics）不出现）、`test_hybrid_returns_fused`。
- [ ] **Step 7: 运行** `make test-kb-real -k "bm25 or category_filter or hybrid"` PASS。
- [ ] **Step 8: 提交** `feat: Milvus hybrid schema with native BM25 and category filter`；dev-notes。

### Task 6: Reranker

**Files:**
- Create: `app/knowledge/reranker.py`
- Modify: `tests/knowledge/fakes.py`
- Test: `tests/knowledge/test_reranker.py`、`tests/integration/test_kb_real.py`

**Interfaces:**
- Produces: `class RerankerUnavailableError(Exception)`（**不是** `KnowledgeUnavailableError` 子类：registry 不重试它，见 Task 9）。
- Produces: `class Reranker(Protocol): def score(self, query: str, passages: list[str]) -> list[float]`（同步，0–1，与 passages 一一对应）。
- Produces: `class BgeReranker`：`__init__(model_dir: str, device: str, hf_home: str, *, batch_size: int = 32, max_length: int = 512)`；目录不存在 → `FileNotFoundError("Run `make kb-model` first ...")`；`threading.Lock` 串行（同 `BgeM3Embedder`）；`compute_score(pairs, normalize=True, batch_size=..., max_length=...)`；任何推理异常包成 `RerankerUnavailableError`；空 passages 返回 `[]`；单条时 FlagEmbedding 返回标量也要转成列表。
- Produces: `FakeReranker(fail: bool = False)`：分数 = 查询词与段落词的重叠比例（小写），`fail=True` 时抛 `RerankerUnavailableError`。

- [ ] **Step 0: Context7** 核对 `FlagReranker` 构造参数与 `compute_score` 的批量 / 单条返回类型。
- [ ] **Step 1: 写失败测试** `test_bge_reranker_missing_dir`（`FileNotFoundError`）、`test_bge_reranker_wraps_errors`（monkeypatch 内部模型的 `compute_score` 抛 `RuntimeError` → `RerankerUnavailableError`）、`test_single_passage_returns_list`、`test_fake_reranker_orders_by_overlap`。
- [ ] **Step 2: 运行** FAIL → **Step 3: 实现** → **Step 4: 运行** PASS。
- [ ] **Step 5: GPU 测试**（`@pytest.mark.gpu`）`test_bge_reranker_real_scores`：postage 问题对运费段落分数 > 对支付段落，且都在 0–1。`make test-kb-real -k reranker` PASS。
- [ ] **Step 6: 提交** `feat: bge-reranker-v2-m3 reranker`；dev-notes。

### Task 7: Query 理解：同义词、过滤表达式、改写器

**Files:**
- Create: `app/knowledge/query.py`、`app/prompts/rewrite.py`、`evals/rewrite_cases.jsonl`、`evals/run_rewrite_eval.py`
- Test: `tests/knowledge/test_query.py`

**Interfaces:**
- Produces: `class Synonyms`：`@classmethod load(path: str | Path) -> Synonyms`（文件缺失 → 空表并 warning）；`expand(text: str) -> str`：小写、按 `[a-z0-9]+` 切词，也匹配多词短语（如 `shipping fee`），返回 `text + " " + 命中组里其余说法（去重、保持组内顺序）`；无命中返回原文。
- Produces: `category_filter(product_category: str | None) -> str | None`：`None` → `None`；合法品类（`PRODUCT_CATEGORIES` 里除 `general`）→ `'product_category in ["<c>", "general"]'`；传 `"general"` → `'product_category in ["general"]'`；其他 → `ValueError`。
- Produces: `Rewriter = Callable[[str], Awaitable[str]]`；`build_rewriter(model: BaseChatModel, method: str) -> Rewriter`：`REWRITE_PROMPT | model.with_structured_output(RewriteResult, method=method)`，`RewriteResult(standard_question: str)`；任何异常、空串、超过 300 字符 → 返回原句并 `logger.warning`。
- `REWRITE_PROMPT`（`app/prompts/rewrite.py`）：英文，要求把一句口语 / 带情绪 / 错拼 / 模糊的顾客问题改写成一句规范英文问题；保留所有型号、数字、商品名原样；多个问题时保留全部；不回答问题、不加信息。

- [ ] **Step 1: 写失败测试** `test_synonym_expand_single_and_phrase`（`"how much is postage"` 扩出 `shipping fee`、`delivery charge`；`"shipping fee?"` 扩出 `postage`）、`test_synonym_expand_no_hit_returns_input`、`test_category_filter_values`（三种合法输入的精确字符串）、`test_category_filter_rejects_unknown`（`'toys'`、`'electronics" or 1==1'` → `ValueError`）、`test_rewriter_falls_back_on_error`（`ScriptedChatModel` 抛错 → 返回原句）、`test_rewriter_falls_back_on_empty`。
- [ ] **Step 2: 运行** FAIL → **Step 3: 实现** → **Step 4: 运行** PASS。
- [ ] **Step 5: 改写 prompt 验证（纯 Prompt 任务，样例代替 TDD）**：`rewrite_cases.jsonl` ≥ 25 条 `{"query", "must_contain": [...], "must_not_contain": [...]}`（口语 / 错拼 / 情绪 / 带型号；型号必须原样保留），`run_rewrite_eval.py` 用真上游跑一遍，打印每条改写结果与通过率；`make eval-rewrite`。期望 ≥ 90% 通过，不达标改 prompt 再跑；结果与失败样例记 dev-notes。
- [ ] **Step 6: 提交** `feat: query rewrite, synonym expansion and category filter`；dev-notes。

### Task 8: `RetrievalPipeline` 与四策略

**Files:**
- Create: `app/knowledge/pipeline.py`
- Modify: `tests/knowledge/fakes.py`（`make_fake_pipeline(...)`）
- Test: `tests/knowledge/test_pipeline.py`

**Interfaces:**
- Consumes: Task 5 `VectorStore`、Task 6 `Reranker`、Task 7 `Synonyms` / `category_filter` / `Rewriter`、ch03 `Embedder`。
- Produces: `Strategy = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]`；`STRATEGIES: tuple[Strategy, ...]`。
- Produces: `@dataclass(frozen=True) Evidence(chunk_id: int, section_path: str | None, question: str, answer: str, category: str, content_type: str | None, product_category: str, retrieval_score: float, rerank_score: float | None)`；`question` = `questions` 第一行。
- Produces: `@dataclass(frozen=True) PipelineResult(raw_question: str, standard_question: str, bm25_query: str, strategy: Strategy, status: Literal["sufficient", "low_confidence"], items: list[Evidence], top_score: float | None)`；`items` 按相关度降序（**未**首尾排布）。
- Produces: `class RetrievalPipeline`：`__init__(session_factory, embedder, store, reranker, rewriter, synonyms, *, dense_top_k, sparse_top_k, rrf_k, fusion_top_k, rerank_top_k, min_rerank_score)`；`async run(question: str, *, product_category: str | None = None, strategy: Strategy = "hybrid_rerank", rewrite: bool = True, gate: bool = True) -> PipelineResult`；`async route_scores(question, *, product_category=None) -> dict[int, dict[str, float | None]]`（给 `/kb` 自测：每个 chunk 的 `dense` / `bm25` / `rrf` / `rerank` 分）。
- 规则（spec §7.1、§7.4）：
  - `rewrite=False` 时 `standard_question = question`（评估检索段的消融开关，默认开）。
  - `dense` / `bm25`：单路取 `fusion_top_k` 后截 `rerank_top_k`；`hybrid`：`hybrid_search` 截 `rerank_top_k`；`hybrid_rerank`：`hybrid_search(limit=fusion_top_k)` → MySQL → reranker 对 `(standard_question, vector_text(...))` 打分 → 降序截 `rerank_top_k`。
  - MySQL 只取 `vectorize_status == "done"` 的行，保持检索顺序（沿用 ch03）。
  - 闸门只在 `strategy == "hybrid_rerank" and gate`：`items` 为空或 `top_score < min_rerank_score` → `status="low_confidence"`，`items` 仍返回（评估要看）；其他策略 `status="sufficient"`（空结果也是 `low_confidence`）。
  - 同步的 embed / Milvus / rerank 一律 `asyncio.to_thread`。
  - `RerankerUnavailableError`、`KnowledgeUnavailableError` 原样上抛。

- [ ] **Step 1: 写失败测试**（fake embedder / store / reranker / rewriter，`seed_kb` 扩展出一条 electronics 的 `K8` chunk 与一条 apparel chunk）：`test_hybrid_rerank_orders_by_rerank_score`、`test_low_confidence_when_top_below_threshold`（`min_rerank_score=0.99` → `low_confidence`，`items` 非空）、`test_gate_off_returns_sufficient`、`test_strategies_differ_only_in_retrieval`（同一问题四策略都用同一 `standard_question` / `bm25_query`；`dense` 不调 BM25、`bm25` 不调 embedder、只有 `hybrid_rerank` 调 reranker）、`test_category_filter_passed_to_store`、`test_synonyms_only_on_bm25_query`（`bm25_query` 含扩展词、embedder 收到的是 `standard_question`）、`test_pending_rows_dropped`、`test_reranker_error_propagates`。
- [ ] **Step 2: 运行** FAIL → **Step 3: 实现** → **Step 4: 运行** PASS。
- [ ] **Step 5: 提交** `feat: retrieval pipeline with four strategies`；dev-notes。

### Task 9: 首尾排布编号与 `query_faq` 新契约

**Files:**
- Create: `app/knowledge/citations.py`
- Modify: `app/tools/definitions/faq.py`、`app/tools/registry.py`、`app/tools/__init__.py`（`build_registry` 给 `query_faq` 传单独超时）、`evals/tool_cases.jsonl`
- Test: `tests/knowledge/test_citations.py`、`tests/tools/test_faq_tool.py`、`tests/tools/test_registry.py`

**Interfaces:**
- Produces: `edge_order(items: Sequence[T]) -> list[T]`：输入按相关度降序，输出 `r1, r3, r5, …, …, r4, r2`（spec §7.3；10 条时 `[1,3,5,7,9,10,8,6,4,2]`）。
- Produces: `@dataclass(frozen=True) Citation(n: int, chunk_id: int, section_path: str | None, question: str, answer: str)`；`to_dict()` 返回 `{"n","chunk_id","section_path","question","answer"}`（= `faith_cases.citations` 快照格式）。
- Produces: `number_evidence(items: list[Evidence], start: int = 1) -> list[Citation]`（先 `edge_order` 再从 `start` 编号）。
- Produces: `query_faq(question: str, product_category: ProductCategory | None = None, context=...)`：`question` 1–300 字符（去首尾空白）；`ProductCategory = Literal["electronics","apparel","home","beauty","sports","books"]`。返回（spec §6.1）`{"ok": True, "evidence": "sufficient", "standard_question": ..., "items": [Citation.to_dict() ...]}` 或 `{"ok": True, "evidence": "low_confidence", "standard_question": ..., "top_score": x, "threshold": t, "items": [], "message": "No reliable FAQ evidence."}`（`top_score` 无结果时为 `null`；`threshold` 由 `RetrievalPipeline.min_rerank_score` 只读属性提供）。`ToolContext.knowledge` 现在是 `RetrievalPipeline`。工具描述：「Pass the customer's question as they asked it (in English), do not reduce it to keywords. Set product_category only when the conversation makes the product category clear.」
- Produces: `ToolRegistry.register(tool, *, timeout: float | None = None)`（单工具超时，`None` 用全局）；`RerankerUnavailableError` → 立即返回 `_UNAVAILABLE`，不重试。

- [ ] **Step 1: 写失败测试** `test_edge_order_ten`、`test_edge_order_small`（0、1、2、3 条）、`test_number_evidence_start_offset`（`start=11` → 编号 11–20）；`test_query_faq_returns_numbered_items`（fake pipeline，`items[i]["n"] == i+1` 且顺序为首尾排布）、`test_query_faq_low_confidence_payload`、`test_query_faq_accepts_model_numbers`（`"Is the K8 compatible with Mac?"` 通过校验）、`test_query_faq_rejects_unknown_category`（`"toys"` → registry 返回 `Invalid arguments`）；`test_registry_per_tool_timeout`、`test_reranker_failure_is_not_retried`（工具抛 `RerankerUnavailableError`，调用次数 == 1，内容为 unavailable 文案）。
- [ ] **Step 2: 运行** FAIL → **Step 3: 实现** → **Step 4: 运行** PASS（ch03 的 `query_faq` 关键词测试按新契约改写）。
- [ ] **Step 5: 工具选择评估**：`tool_cases.jsonl` 的 FAQ 用例保持 `expect_args: {}`，新增 2 条带型号的用例（`"Can I take the Power Bank 20000mAh on a plane?"`、`"Does the K8 keyboard work with a Mac?"` → `query_faq`）；`make eval-tool` 跑一遍，记结果。
- [ ] **Step 6: 提交** `feat: query_faq takes the question and returns edge-ordered numbered evidence`；dev-notes。

### Task 10: `ChatService`：重编号、自评、拒答、入池、引用事件

**Files:**
- Create: `app/knowledge/self_check.py`、`app/prompts/self_check.py`、`app/services/faq_turn.py`
- Modify: `app/services/chat_service.py`、`app/repositories/messages.py`、`app/core/sse.py`、`app/api/routes/chat.py`
- Test: `tests/services/test_faq_turn.py`、`tests/services/test_chat_service.py`、`tests/core/test_sse.py`、`tests/api/test_chat.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) FaqCheck(call_id: str, useful: bool, reason: str)`；`SelfChecker = Callable[[str, list[FaqCall]], Awaitable[dict[str, FaqCheck]]]`；`build_self_checker(model, method) -> SelfChecker`：structured output `SelfCheckResult(checks: list[{call_id, useful, reason}])`；异常 / 缺某个 `call_id` → 该调用按 `useful=True`、`reason="self-check unavailable"` 并 warning（spec §8.1）。
- Produces（`faq_turn.py`）：
  - `@dataclass FaqCall(call_id: str, question: str, payload: dict)`（`payload` 是 `query_faq` 的结果 JSON）。
  - `renumber(tool_results: list[ToolResult]) -> tuple[list[ToolResult], list[FaqCall], list[Citation]]`：按调用顺序给每个 `ok` 且 `evidence == "sufficient"` 的 `query_faq` 结果重编号（第 k 个从前面累计最大 `n` + 1 开始），重写 ToolMessage 内容；非 FAQ / 失败结果原样返回。
  - `@dataclass FaqOutcome(citations: list[Citation], refused: list[tuple[str, str, str]], pool_rows: list[LowConfidenceRow])`，`refused` 元素是 `(call_id, source, reason)`。
  - `async assess(raw_question: str, faq_calls: list[FaqCall], self_checker: SelfChecker) -> FaqOutcome`：`low_confidence` 的调用 → `retrieval_low_conf`（reason：`f"top1 rerank score {s:.2f} < threshold {t:.2f}; standard question: {q}"`；`s`、`t` 取自 payload 的 `top_score`、`threshold`——Task 9 的 low_confidence payload 因此也带 `"threshold"`）；对其余 `sufficient` 调用跑一次自评，`useful=False` → `self_check`。`pool_rows` 每个 source 最多一行，`reason` 用 `"; "` 连接各子问题的 `"{question}: {reason}"`。`citations` 只含未被拒的调用的证据。
  - `refusal_instruction(outcome: FaqOutcome) -> SystemMessage | None`：有被拒子问题时返回一条英文指示（列出被拒的子问题；必须明确告诉顾客无法确认、不得凭常识作答、提议建工单；其余子问题照常回答并带 `[n]`）。
- Produces: `LowConfidenceRow(raw_question: str, source: str, reason: str)`；`MessageRepository.append_turn(conversation_id, messages, *, low_confidence: Sequence[LowConfidenceRow] = ())`——同一事务写入。
- Produces: `ChatEvent` 新增 `@dataclass(frozen=True) Citations(items: list[Citation])`；`sse.citations_event(items) -> ServerSentEvent(event="citations", data={"citations": [{"n","chunk_id","section_path","question"}]})`；`chat.py` 路由分派该事件。
- `ChatService.__init__` 新增 `self_checker: SelfChecker | None = None`（`None` = 不自评，ch02 测试不受影响）；`knowledge` 参数类型改为 `RetrievalPipeline | None`。
- 流程：工具执行完 → `renumber` → `assess` → follow-up = `[*base, ai_call_msg, *renumbered_tool_messages]` + （有拒答时）`refusal_instruction` → 流最终回答 → 若有 citations 则在返回前 `yield Citations(...)` → `append_turn(..., low_confidence=outcome.pool_rows)`。持久化的 ToolMessage 是重编号后的版本。拒答指示 `SystemMessage` **不**持久化。

- [ ] **Step 1: 写失败测试（`faq_turn`）** `test_two_faq_calls_numbered_continuously`（两个结果各 3 条 → 第二个编号 4–6，返回的 citations 与重写后的 ToolMessage 内容逐条一致）、`test_low_conf_call_goes_to_pool`、`test_self_check_false_goes_to_pool`、`test_mixed_turn_refuses_only_failed_call`（一个够一个不够 → `refused` 只含后者、citations 只含前者）、`test_pool_rows_one_per_source`（两个 low_conf 调用 → 一行，reason 含两个问题）、`test_self_check_failure_counts_as_useful`、`test_refusal_instruction_none_when_all_answered`。
- [ ] **Step 2: 写失败测试（`ChatService`，ScriptedChatModel + fake pipeline）** `test_faq_turn_emits_citations_before_end`、`test_refusal_turn_persists_pool_row`（行的 `raw_question` 是用户原话、`conversation_id` 正确、`source == "retrieval_low_conf"`）、`test_aborted_refusal_turn_writes_no_pool_row`（最终回答流中途 `fail_after` → 无入池行、无消息）、`test_tool_error_writes_no_pool_row`（fake pipeline 抛 `RerankerUnavailableError` → 工具结果是错误、无入池行）、`test_refusal_instruction_not_persisted`、`test_no_self_check_without_faq`（只调订单工具时 self_checker 未被调用）。SSE：`test_citations_event_shape`；API：`test_chat_stream_emits_citations_event`。
- [ ] **Step 3: 运行** FAIL → **Step 4: 实现** → **Step 5: 运行** `uv run pytest` 全绿。
- [ ] **Step 6: 自评 prompt 验证（纯 Prompt，样例代替 TDD）**：在 `.scratch/` 写 8 组手工样例（证据够 / 不够 / 部分够），真上游跑 `build_self_checker`，判断与预期一致率 ≥ 7/8，不达标改 prompt；结果记 dev-notes。
- [ ] **Step 7: 提交** `feat: per-call self-check, refusal, low-confidence pool and citations event`；dev-notes。

### Task 11: System Prompt：引用、拒答、负面知识（纯 Prompt 任务）

**Files:**
- Modify: `app/prompts/customer_service.py`、`evals/prompt_cases.jsonl`、`evals/run_prompt_eval.py`（如需新检查类型）
- Test: `tests/prompts/test_customer_service.py`

**Interfaces:**
- 规则文本（英文，加进现有编号规则）：
  - 引用：answers based on FAQ evidence must end each such sentence with the evidence number in square brackets, e.g. `[2]`; only use numbers present in this turn's evidence; never invent a number.
  - query_faq 用法：pass the customer's question as asked; if `evidence` is `low_confidence` or a system note says evidence is insufficient, say clearly that you cannot confirm it and offer a support ticket — never answer from general knowledge.
  - 负面知识（spec §8.4，逐字口径）：refund timing may be stated only as the policy says it ("According to our policy, refunds are issued within 5–7 business days after we receive the item"); never promise a specific date the money will arrive, never guarantee it, and do not add remarks about bank processing times. Delivery: quote the policy timeframe only, never promise a delivery date. Never guarantee stock or restock dates. (ch02 规则 3 补偿 / 折扣 / 例外保留。)
  - 删除 ch02 规则 2 里「call query_faq first with 1-3 English keywords」的说法。

- [ ] **Step 1: 结构性测试**（防回退，不是行为 TDD）：`test_prompt_has_citation_rule`（含 `[2]` 示例与 "never invent"）、`test_prompt_has_refund_policy_wording`（含 `5–7 business days` 与 "bank" 的禁止句）、`test_prompt_no_keyword_instruction`（不再含 `1-3 English keywords`）。运行 FAIL → 改 prompt → PASS。
- [ ] **Step 2: 行为验证（评估集代替 TDD）**：`prompt_cases.jsonl` 新增 ≥ 5 条：退款要多久（答案含 `5–7 business days`、不含具体星期 / 日期、不含 `bank`）、问送达日期（不承诺日期）、知识库外问题（明确拒答 + 提工单）、带型号的规格问题（答案含 `[n]`）、要求补偿（不承诺）。`make eval-prompt`（需 Task 12 的依赖接线完成后才能跑真 `query_faq`：若 Task 12 未完成，先只跑不依赖检索的条目，Task 12 后补跑全量）。结果记 dev-notes。
- [ ] **Step 3: 提交** `feat: system prompt citation, refusal and negative-knowledge rules`；dev-notes。

### Task 12: API 接线、`/kb` 分路自测、健康检查

**Files:**
- Modify: `app/api/deps.py`、`app/main.py`、`app/api/routes/kb.py`、`app/api/routes/health.py`、`app/knowledge/service.py`、`app/web/kb.html`（只改检索自测区块：策略下拉 + 分路分数列）、`evals/harness.py`、`evals/run_kb_eval.py`
- Test: `tests/api/test_kb.py`、`tests/api/test_health.py`

**Interfaces:**
- Produces: `deps.get_reranker() -> BgeReranker`（`lru_cache`）、`deps.get_rewriter()`（`get_chat_model(settings, temperature=0)`）、`deps.get_synonyms()`、`deps.get_pipeline() -> RetrievalPipeline`；`get_chat_service` 传 `knowledge=get_pipeline()`、`self_checker=build_self_checker(...)`；`build_registry` 给 `query_faq` 传 `timeout=settings.kb_tool_timeout_seconds`。`get_vector_store` 的 timeout 维持 `tool_timeout_seconds`。
- `lifespan`：`KB_PRELOAD=true` 时预加载 embedder **和** reranker（失败即启动失败，同 ch03）。
- `/health`（spec §7.1、§13）：取值不变。`get_vector_store` 或 `get_reranker` 未缓存 → `not_loaded`；`count()` 抛 `KnowledgeSchemaError` / `KnowledgeUnavailableError` → `unavailable`；其余沿用 ch03。（`KB_PRELOAD=true` 时 reranker 加载失败直接让启动失败，所以运行中不会出现「reranker 坏了但 /health 是 ok」。）
- ch03 兼容：`KnowledgeRetriever`（dense 单路）保留，只供 `evals/run_kb_eval.py` 使用——把该脚本改为直接构造 `KnowledgeRetriever(..., min_score=0)` 调 `search`（不再经 `KnowledgeService.search`），`make eval-kb` 仍能跑。`deps.get_retriever` 删除。
- `GET /api/kb/chunks/{chunk_id}` → `{id, section_path, questions, answer, content_type, product_category, prev_chunk_id, next_chunk_id}`；不存在或非 `done` → 404 `{"detail": "Chunk not found."}`；表缺失沿用 ch03 的 503 映射。
- `POST /api/kb/search` 请求加 `strategy: Strategy = "hybrid_rerank"`、`product_category: ProductCategory | None = None`、`rewrite: bool = True`；响应改为 `{"standard_question", "bm25_query", "status", "top_score", "items": [{n?, chunk_id, section_path, question, answer, product_category, scores: {dense, bm25, rrf, rerank}}]}`（自测视图：`gate=False` 下也返回 `status` 供参考；`scores` 来自 `route_scores`）。`KnowledgeService.search` 改为委托 `RetrievalPipeline`。
- `evals/harness.build_eval_stack(settings, knowledge=None, session_factory=None, self_checker=None)`。

- [ ] **Step 1: 写失败测试** `test_get_chunk_ok`、`test_get_chunk_404_for_pending_and_missing`、`test_search_strategy_param`（`strategy="bm25"` 时 pipeline 收到 `bm25`）、`test_search_rejects_unknown_strategy`（422）、`test_health_unavailable_on_outdated_schema`（依赖覆盖成 `schema_outdated=True` 的 fake store）。
- [ ] **Step 2: 运行** FAIL → **Step 3: 实现** → **Step 4: 运行** `uv run pytest` 全绿。
- [ ] **Step 5: 真环境升级与冒烟**：`make kb-init-db; make kb-build; make kb-rebuild; make kb-status`（`consistent yes`）；`make dev` 后 `POST /api/kb/search {"query": "does the k8 keyboard work on mac", "strategy": "bm25"}` 首条是 K8 节（验收 2 的手工证据）；`GET /api/kb/chunks/<该 id>` 返回原文；浏览器打开 `/kb` 检索自测，四策略可切、分路分数可见。输出存 `.scratch/` 并摘要进 dev-notes。
- [ ] **Step 6: 提交** `feat: wire hybrid retrieval into the API, chunk lookup and strategy self-test`；dev-notes。

### Task 13: 评估集（数据类任务，校验脚本代替 TDD）

**Files:**
- Create: `evals/rag_cases.jsonl`、`evals/check_rag_cases.py`
- Modify: `Makefile`（`eval-rag-cases`）

**Interfaces:**
- Produces: 每行（spec §9.1）`{"id", "bucket", "difficulty", "query", "product_category", "expect", "answer_points"}`，E 桶加 `sub_queries`（与 `expect` 等长）。`id` 前缀与桶一致（`A01`…`A50`、`B01`…、`C`、`D`、`E`）。`expect` 元素是 `|` 分隔的片段，匹配规则同 ch03 `_matches`（`section_path` 或首行问法，大小写不敏感）。
- Produces: `check_rag_cases.main() -> int`：连真 MySQL，检查：id 唯一且前缀对桶；规模 A≈50 / B≈40 / C≈40 / D≈30 / E≈30（±5）；每桶三种难度都有；A/B/C/E 的每个 `expect` 片段至少匹配一个 `done` chunk；D 桶 `expect == []`；E 桶 `len(sub_queries) == len(expect) >= 2`；B 桶 `query` 都含字面型号 / 规格词。全部通过退出 0，否则逐条列出并退出 1。

- [ ] **Step 1: 写评估集**：A 来自 `returns-policy.md` / `after-sales-manual.md` / `product-faq.md`；B 来自 `product-guides.md` / `product-specs.md`（问法里带型号、规格词，含小写写法如 `k8`、`20000mah`）；C 用口语 / 情绪 / 错拼改写 A 和 B 的意图（覆盖 `synonyms.json` 里的说法）；D 是电商场景内但知识库没有的（如 store pickup、price match、gift wrapping、加急当日达），避免与库里内容近似到让标注有歧义；E 每题 2–3 个意图。`answer_points` 写答案必须出现的事实（如 `4.99 USD`）。
- [ ] **Step 2: 写校验脚本并运行** `make eval-rag-cases`，修到退出 0。
- [ ] **Step 3: 提交** `feat: ch04 RAG eval set with buckets, difficulty and ground truth`；dev-notes（各桶 / 难度题数，标注时发现的知识缺口）。

### Task 14: 评估跑分、报告与 `faith_cases` 台账

**Files:**
- Create: `app/repositories/faith_cases.py`、`evals/rag_metrics.py`、`evals/run_rag_eval.py`、`app/prompts/judge.py`
- Modify: `Makefile`（`eval-rag`）、`.gitignore`（`evals/reports/`）
- Test: `tests/repositories/test_faith_cases.py`、`tests/evals/test_rag_metrics.py`（新目录，加 `__init__.py`）

**Interfaces:**
- Produces: `FaithCaseRepository(session_factory).record_fabrication(*, eval_id, bucket, query, answer, reason, citations: list[dict], judge_model, strategy="hybrid_rerank") -> None`（spec §9.4 / DDL 注释）：新题插入；已存在 → 更新 `answer / reason / citations / judge_model / bucket / query / last_seen_at=now`，`seen_count + 1`；原状态是「已解决」或「无需解决」→ `status="未解决"`、`resolution=None`，`resolved_at` 不动。
- Produces（`rag_metrics.py`，纯函数）：`rank_of(items: list[Evidence], expect: str) -> int | None`；`case_retrieval(items_per_sub: list[list[Evidence]], expects: list[str]) -> RetrievalScore(recall5_all: bool, recall10_all: bool, recall10_any: bool, rr: float)`（E 桶多子问题：全部命中才算 all，MRR 取所有子问题里第一个命中的倒数排名中最好的）；`aggregate(scores) -> dict`；`sweep(top_scores_in_kb: list[float], top_scores_out: list[float], thresholds) -> list[SweepRow(threshold, block_rate, false_refusal_rate)]`；`recommend(rows) -> float`（误拒率 ≤ 5% 的阈值中拦截率最高者，平手取低阈值）；`citation_valid(answer: str, numbers: set[int]) -> bool`。
- Produces: 裁判 `build_judge(model, method)` → `JudgeResult(faithful: bool, reason: str, promise_violation: bool)`；模型用 `settings.judge_model or settings.llm_model`、temperature 0。
- `run_rag_eval.py` 参数 `--strategies`、`--buckets`、`--no-generation`、`--limit N`、`--concurrency N`（默认 4）。流程：
  1. `require_knowledge`；检索段：每题（E 题按 `sub_queries`）× 每策略跑 `pipeline.run(..., gate=False)`（改写结果按问题缓存，四策略共用同一次改写），算指标；`hybrid_rerank` 的 top_score 收集给阈值扫描。
  2. 生成段（除非 `--no-generation`）：每题 × 每策略，用 `build_eval_stack` 同款模型与 prompt 跑主模型工具调用步骤；对它发出的每个 `query_faq` 调用以该策略运行 pipeline（`hybrid_rerank` 带闸门）→ `faq_turn.renumber` → `assess`（自评）→ 最终回答（与 `ChatService` 同一组装：`refusal_instruction` 等）→ 裁判（仅对未全部拒答的题）。**不写**低置信度池（不经 `append_turn`）。
  3. `hybrid_rerank` 判为不忠实的题 → `FaithCaseRepository.record_fabrication(...)`（`citations` 是本题全部 `Citation.to_dict()`）。
  4. 报告 `evals/reports/rag-<YYYYmmdd-HHMMSS>.md` + `.json`：总表、分桶表、按难度表、阈值扫描与推荐值、未召回清单、编造清单（含理由）、「主模型未调 query_faq」清单、承诺违规清单（spec §9.3）。表头写明裁判模型。

- [ ] **Step 1: 写失败测试（台账）** `test_record_new_case`、`test_record_again_increments_and_updates`、`test_relapse_reopens_resolved`（先手工把状态改成「已解决」并写 `resolution`、`resolved_at` → 再记一次：状态「未解决」、`resolution is None`、`resolved_at` 不变、`seen_count == 2`）、`test_citations_json_roundtrip`。
- [ ] **Step 2: 写失败测试（指标）** `test_rank_and_rr`、`test_multi_sub_all_vs_any`、`test_sweep_and_recommend`（构造分数，推荐值精确）、`test_citation_valid`（`"... [3] ... [12]"` 在 `{1..10}` 下为 False）。
- [ ] **Step 3: 运行** FAIL → **Step 4: 实现** 两个模块 → **Step 5: 运行** PASS。
- [ ] **Step 6: 实现 `run_rag_eval.py` 与裁判 prompt**，先 `uv run python -m evals.run_rag_eval --no-generation --limit 10` 冒烟，再 `--limit 10` 带生成冒烟；看报告结构完整。裁判 prompt 属纯 Prompt：用 6 条手工样例（含 2 条故意编造、1 条承诺到账日期）验证判断正确，记 dev-notes。
- [ ] **Step 7: 提交** `feat: four-strategy RAG eval, report and faith_cases ledger`；dev-notes。

### Task 15: 全量评估、阈值校准、验收演示与 README

**Files:**
- Modify: `app/core/config.py`（`kb_rerank_min_score` 默认值）、`.env.example`、`README.md`、`scripts/demo.ps1`（ch04 段）
- Create: `dev-notes/ch04-eval-report.md`、`dev-notes/ch04-demo-output.txt`、`scripts/payloads/chat_out_of_kb.json`、`scripts/payloads/chat_model_number.json`、`scripts/payloads/kb_search_bm25_k8.json`

- [ ] **Step 1: 全量评估** `make eval-rag`，把报告复制为 `dev-notes/ch04-eval-report.md`（验收 1）。
- [ ] **Step 2: 校准** 用报告的推荐阈值更新 `kb_rerank_min_score` 默认值与 `.env.example`（`tests/core/test_config.py` 的默认值断言同步）；重跑 `make eval-rag --no-generation` 确认 D 拦截率 / 误拒率与报告一致。若 `hybrid_rerank` 的 Recall@10 不高于 `dense`，或 B 桶 `bm25` Recall@10 明显低于 `dense`，**停下来**做根因分析（`superpowers:systematic-debugging`），不要调数据去凑数字。
- [ ] **Step 3: 验收演示**（`scripts/demo.ps1` ch04 段，输出存 `dev-notes/ch04-demo-output.txt`）：
  - 验收 2：`POST /api/kb/search` `{"query": "does the k8 keyboard work on mac", "strategy": "bm25"}` 首条是 K8 节；
  - 验收 3：聊天问一条带型号的问题，SSE 里出现 `[n]` 与 `event: citations`，再 `GET /api/kb/chunks/{chunk_id}` 取到原文与章节路径；
  - 验收 4：聊天问知识库外问题（如 "Do you offer gift wrapping?"）→ 明确拒答 + 提议工单；随后 `SELECT * FROM low_confidence_questions ORDER BY id DESC LIMIT 1` 看到原话与入口。
- [ ] **Step 4: README 第 4 章**：升级步骤（`kb-model`、`kb-init-db`、`kb-build`、`kb-rebuild`）、命令表（`eval-rag`、`eval-rag-cases`、`eval-rewrite`）、配置项、架构图（spec §4 的 mermaid）、`query_faq` 新契约、SSE `citations` 事件、`/api/kb/chunks/{id}`、已知限制（每轮 FAQ 多两次 LLM 调用；裁判默认与被测同模型；反馈只在前端；台账无管理页）。更新 README 顶部标题与 ch03「Known limitations」里已经解决的条目。
- [ ] **Step 5: 全量回归** `uv run pytest`、`make test-kb-real`、`make eval-tool`、`make eval-prompt`，结果记 dev-notes。
- [ ] **Step 6: 提交** `docs: ch04 eval report, calibrated threshold, demo and README`；dev-notes。

---

## 计划之后（不在本计划的任务里）

1. **前端 Vibe Coding**（spec §10）：引用角标可点 + 浮层、👍/👎 一次性锁定、localStorage。用户描述效果、我直接改，浏览器实测；dev-notes 记一段。
2. **整分支 code review → finish**（`superpowers:requesting-code-review`、`superpowers:finishing-a-development-branch`），各记 dev-notes。
