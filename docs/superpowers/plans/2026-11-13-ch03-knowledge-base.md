# Ch03 知识库与向量语义检索 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建一个 Markdown 文档 + 历史对话双来源的知识库（MySQL 原文 + Milvus 向量双写、可幂等重跑），把 `query_faq` 内部换成 BGE-M3 dense 向量检索，并提供 `/kb` 管理页。

**Architecture:** `app/knowledge/` 下按职责拆模块：纯函数切分器 → 指纹去重入库（pending）→ 批量向量化 upsert Milvus 回填 done；挖掘 job 走 LLM 结构化抽取 → 暂存表 → 问法对问法去重 → 入库。`KnowledgeService` 是 CLI 与 `/api/kb/*` 共用的门面；`KnowledgeRetriever` 经 `ToolContext.knowledge` 注入 `query_faq`。单测全部用 `FakeEmbedder` / `FakeVectorStore` / SQLite，真实 GPU + Milvus 走 marker 集成测试和评估脚本。

**Tech Stack:** Python 3.12、FastAPI、SQLAlchemy 2.0 async（aiomysql / aiosqlite）、LangChain `ChatOpenAI.with_structured_output`、FlagEmbedding 1.3+（`BGEM3FlagModel`）、torch 2.14.1+cu130、pymilvus 2.6.x（`MilvusClient`）、Milvus v2.6.22 Standalone（Docker）。

**Spec:** `docs/superpowers/specs/2026-11-13-ch03-knowledge-base-design.md`（下称 spec；执行者必须同时读 spec）

## 已在计划阶段核实（Context7 + 本机实测，记入 dev-notes 阶段 1.5）

- `MilvusClient`：`create_schema()` / `add_field(..., is_primary=True)`、`prepare_index_params()` + `add_index(field_name="vector", index_type="HNSW", metric_type="COSINE", params={"M": 16, "efConstruction": 200})`、`create_collection(collection_name, schema=, index_params=)`、`upsert(collection_name, data=[{"id":..,"vector":..}])`（同主键幂等覆盖）、`search(collection_name, data=[vec], limit=, search_params={"metric_type":"COSINE","params":{"ef":64}})` 返回 `[[{"id":..,"distance":..}]]`（COSINE 时 distance 即相似度，越大越近）、`delete(collection_name, ids=[...])`、`get_collection_stats(name)["row_count"]`、`has_collection`、`drop_collection`、`flush(name)`。
- `BGEM3FlagModel(path, use_fp16=True, devices=["cuda:0"])`；`model.encode(texts, batch_size=, max_length=)["dense_vecs"]` 返回 `np.ndarray (n, 1024)`，已归一化（实测 norm ≈ 1.0）。
- 本机实测：torch 2.14.1+cu130 在 RTX 5070 Ti 上 `cuda=True`；BGE-M3 加载 1.9 s；模型在 `F:/models/bge-m3`（`pytorch_model.bin` + `colbert_linear.pt` + `sparse_linear.pt` + tokenizer）。
- 实测分数：单词 `postage` 对「delivery charges」块 0.476、对 payment 块 0.447（区分度弱）；`shipping fee` 对 delivery 0.661。→ `KB_MIN_SCORE` 必须由 Task 12 评估集校准，FAQ 文档要给运费条目写多个真实问法（含 postage / shipping cost）。
- uv：`[tool.uv] cache-dir` 必须是绝对路径；torch 走 explicit index `pytorch-cu130`。均已写入 `pyproject.toml` 并 `uv sync` 成功（Task 1 提交）。
- Milvus compose：复用本机已拉取的镜像 `quay.io/coreos/etcd:v3.5.16`、`milvusdb/minio:RELEASE.2024-05-28T17-19-04Z`（MinIO 官方已从 Docker Hub 下架 `minio/minio`）、`milvusdb/milvus:v2.6.22`，配置照搬 mewhelp 已验证可用的 compose。

## Global Constraints

- **不碰 C 盘**：uv 缓存 `F:/caches/uv`；HF 缓存 `HF_HOME=F:/caches/huggingface`（代码里在导入 FlagEmbedding 前 `os.environ.setdefault`）；模型目录 `F:/models/bge-m3`；临时文件 `.scratch/`（已 gitignore）；运行 uv / pytest 的 shell 设 `TEMP=TMP=F:\caches\tmp`；不改系统 / 用户环境变量，不注册系统计划任务。
- 技术选型定死（spec §2）：BGE-M3 + FlagEmbedding 进程内 GPU；Milvus Standalone；自写切分器。走不通就停下来问用户，不换方案。
- 用库 / 框架接口前先查 Context7，并在 dev-notes 记录核对结果；本计划「已核实」一节覆盖了 pymilvus / FlagEmbedding / uv，新增用法（如 FastAPI 新接口）仍需查。
- 语言：代码、Prompt、知识文档、UI、接口文案、评估集全英文；spec / plan / dev-notes 中文。
- `query_faq` 契约结构不变：入参 `keyword` 正则 `^[A-Za-z][A-Za-z'-]*( [A-Za-z][A-Za-z'-]*){0,2}$`；出参键 `ok / items[{question, answer, category}] / truncated`，空结果 `{"ok": True, "items": [], "truncated": False, "message": "No FAQ matched."}`。
- 端口：MySQL 3307；Milvus 19531→19530、9092→9091（mewhelp 占 19530 / 9091）。
- 默认值：`KB_CHUNK_MAX_CHARS=400`、`KB_CHUNK_OVERLAP_CHARS=80`、`KB_TOP_K=5`、`KB_MIN_SCORE=0.45`（Task 12 校准）、`KB_VECTORIZE_BATCH=32`、`KB_MINE_BATCH_SIZE=10`、`KB_DEDUP_THRESHOLD=0.88`（Task 12 校准）。
- 固定分类表：`returns, refunds, exchanges, delivery, payment, orders, warranty, invoice, gift cards, membership, products, other`。
- 每完成一个任务，controller 在 `dev-notes/ch03.md` 追加一段（用户原话 / 产出 / 纠偏 / 翻车），不许收尾补记。
- 非可单测产出（知识文档、Prompt、阈值）用标注样例或评估集跑一遍替代 TDD 的红绿步骤，其余步骤照走。

## Review Focus

1. **中断落在「Milvus 已写、MySQL 未改 done」之间**：重跑必须同主键覆盖、不多条，且最终 MySQL done 数 = Milvus row_count。→ Task 6 `test_crash_after_upsert_before_mark_done_reruns_cleanly`。
2. **入库内容含 Markdown 表格以外的「伪表格」/ 代码块 / 列表**：切分不能把列表项拆成半句，也不能把 `|` 出现在正文里的句子误判成表格。→ Task 3 `test_pipe_in_prose_is_not_a_table`、`test_bullet_list_kept_whole_within_paragraph`。
3. **检索时 Milvus 不可用 / 集合不存在**（Docker 没开是本项目真实发生过的事）：`query_faq` 返回 registry 的 "temporarily unavailable"，聊天不 500；`/kb` 概览显示 Milvus 不可达而不是报错页。→ Task 8 `test_knowledge_unavailable_is_retried_then_unavailable`（registry）与 `test_faq_store_down_returns_unavailable`（经 registry 执行 `query_faq`，fake store `fail=True` → `ok is False`、`error == "The lookup service is temporarily unavailable."`）、Task 6 `test_status_when_store_down`、Task 11 `test_store_down_returns_503`。
4. **Milvus 里有、MySQL 里没 done 的 id**（对账不一致期间被检索到）：检索结果只返回 MySQL `done` 行，丢掉孤儿 id。→ Task 8 `test_retriever_drops_ids_not_done_in_mysql`。
5. **同一会话在两次挖掘之间新增了消息**：本章按会话粒度记已挖，已挖会话的新消息不会再挖（已知限制，写进 README / dev-notes，不做增量）。→ Task 9 `test_mined_conversation_is_not_reextracted`（钉住行为）。

---

## File Structure

| 文件 | 职责 |
|---|---|
| `pyproject.toml`、`uv.lock` | 新依赖、uv 缓存目录、torch cu130 源（已改，Task 1 提交） |
| `docker-compose.yml` | 新增 etcd / minio / milvus 服务 |
| `Makefile` | `db-up` 等 Milvus；`kb-*`、`eval-kb`、`test-kb-real` 目标 |
| `.env.example`、`app/core/config.py` | 新配置项 |
| `db/init/03_knowledge.sql` | ch03 DDL（spec 附录 A） |
| `app/db/models.py` | `KnowledgeChunk`、`QaExtractionStaging`、`QaMinedConversation` ORM |
| `app/knowledge/types.py` | `ChunkDraft`、`CATEGORIES`、`vector_text`、`fingerprint`、`is_key_clause` |
| `app/knowledge/chunker.py` | `chunk_markdown` 纯函数 |
| `app/knowledge/embedder.py` | `Embedder` 协议、`BgeM3Embedder` |
| `app/knowledge/vector_store.py` | `VectorStore` 协议、`MilvusVectorStore`、`KnowledgeUnavailableError` |
| `app/knowledge/ingest.py` | 文档 / 手工录入入库（指纹去重、前后指针） |
| `app/knowledge/vectorize.py` | pending → Milvus → done；状态对账 |
| `app/knowledge/retriever.py` | 在线检索 |
| `app/knowledge/mining.py` | 种子对话、分批抽取、去重入库 |
| `app/knowledge/service.py` | `KnowledgeService` 门面（锁、重建、预览、材料清单） |
| `app/knowledge/cli.py` | 命令入口 |
| `app/prompts/mining.py` | 挖掘 Prompt |
| `app/tools/definitions/faq.py`、`app/tools/registry.py`、`app/services/chat_service.py`、`app/api/deps.py`、`app/main.py`、`app/api/routes/health.py` | 检索接入与生命周期 |
| `app/api/routes/kb.py` | `/api/kb/*` |
| `app/web/kb.html` | 管理页 |
| `data/kb/{returns-policy,product-faq,after-sales-manual,product-specs}.md`、`data/kb/history_seed.sql` | 知识材料与种子对话 |
| `evals/kb_retrieval_cases.jsonl`、`evals/run_kb_eval.py`、`evals/kb_mining_cases.jsonl`、`evals/run_kb_mining_eval.py` | 检索与挖掘评估 |
| `tests/knowledge/*`、`tests/knowledge/fakes.py` | 单测与 fake |

---

### Task 1: 依赖、配置、Milvus 部署

**Files:**
- Modify: `pyproject.toml`（已改：torch / FlagEmbedding / pymilvus / huggingface-hub、`[tool.uv]`；本任务再给 pytest `markers` 加 `milvus: needs the Docker Milvus`、`gpu: needs the local BGE-M3 on CUDA`）、`uv.lock`、`.gitignore`（已加 `.scratch/`、`data/kb/manual/`）、`docker-compose.yml`、`Makefile`、`app/core/config.py`、`.env.example`、`README.md`
- Test: `tests/core/test_config.py`

**Interfaces:**
- Produces: `Settings` 新字段 `milvus_uri: str = "http://127.0.0.1:19531"`、`milvus_collection: str = "knowledge"`、`embedding_model_name: str = "BAAI/bge-m3"`、`embedding_model_dir: str = "F:/models/bge-m3"`、`embedding_device: str = "cuda"`、`hf_home: str = "F:/caches/huggingface"`、`kb_docs_dir: str = "data/kb"`、`kb_chunk_max_chars: int = 400`、`kb_chunk_overlap_chars: int = 80`、`kb_top_k: int = 5`、`kb_min_score: float = 0.45`、`kb_vectorize_batch: int = 32`、`kb_mine_batch_size: int = 10`、`kb_dedup_threshold: float = 0.88`、`kb_preload: bool = True`（lifespan 是否预热模型）。数值字段加 `Field(gt=0)` / `ge` 约束，`kb_min_score`、`kb_dedup_threshold` 在 `[0, 1]`。

- [ ] **Step 1: 写失败测试** `test_kb_defaults`：`Settings(llm_api_key="x")` 的上述 15 个字段等于默认值；`test_kb_top_k_must_be_positive`：`kb_top_k=0` 抛 `ValidationError`；`test_kb_min_score_range`：`kb_min_score=1.5` 抛 `ValidationError`。
- [ ] **Step 2: 运行** `uv run pytest tests/core/test_config.py -v` → 新测试 FAIL（属性不存在）。
- [ ] **Step 3: 实现** `Settings` 新字段；`.env.example` 追加「Chapter 3」段（每个变量一行注释）。
- [ ] **Step 4: 运行** 同上 → PASS；`uv run pytest` 全绿。
- [ ] **Step 5: compose** 新增服务 `etcd` / `minio` / `milvus`（镜像与环境变量、command、healthcheck 照抄 mewhelp compose，见「已核实」），`container_name` 不写（让 compose 按项目名生成，避免与 mewhelp 冲突），全部 `restart: unless-stopped`，命名卷 `milvus-etcd`、`milvus-minio`、`milvus-data`，`milvus` 端口 `"19531:19530"`、`"9092:9091"`，`depends_on: [etcd, minio]`；minio 不映射端口。
- [ ] **Step 6: Makefile** `db-up` 改为 `docker compose up -d --wait mysql milvus`；`help` 补新目标说明（后续任务的目标在各自任务里加）。
- [ ] **Step 7: 验证**（先确保 Docker Desktop 已启动）`make db-up` 退出码 0；`docker compose ps` 显示 mysql、milvus `healthy`；`uv run python -c "from pymilvus import MilvusClient; print(MilvusClient(uri='http://127.0.0.1:19531').list_collections())"` 输出 `[]`。
- [ ] **Step 8: README** 增「Chapter 3 setup」：Docker 先启动、`make db-up`、模型下载命令（Task 4 提供）、所有缓存在 F 盘。
- [ ] **Step 9: Commit** `feat: ch03 dependencies, settings and Milvus standalone`

### Task 2: 数据库表与 ORM

**Files:**
- Create: `db/init/03_knowledge.sql`
- Modify: `app/db/models.py`、`Makefile`（`kb-init-db`）
- Create: `scripts/kb_init_db.py`
- Test: `tests/db/test_models.py`、`tests/integration/test_mysql.py`

**Interfaces:**
- Produces: ORM `KnowledgeChunk`（表 `knowledge_chunks`，字段与附录 A 一致；`vectorize_status` 为 `Enum("pending","done")` 默认 `"pending"`；`is_key_clause: bool`；`prev_chunk_id` / `next_chunk_id` 自引用 FK `ondelete="SET NULL"`）、`QaExtractionStaging`（表 `qa_extraction_staging`，含 `category`，`status` 为 `Enum("extracted","kept","discarded")`）、`QaMinedConversation`（表 `qa_mined_conversations`，`conversation_id` 主键 FK → `conversations.id` `ondelete="CASCADE"`）。索引名与 DDL 一致（`idx_category`、`idx_vectorize_status`、`idx_batch_no`、`idx_status`；SQLite 同库内索引名需唯一时加表前缀，参照 ch02 `idx_tickets_conversation_id` 的做法）。
- Produces: `uv run python scripts/kb_init_db.py`：对 `DATABASE_URL` 执行 `03_knowledge.sql` 中**尚不存在**的 `CREATE TABLE`（先查 `information_schema.tables`），打印 `created: [...] skipped: [...]`。

- [ ] **Step 1: 写失败测试** `test_knowledge_tables_create_on_sqlite`：`Base.metadata.create_all` 后能插入一条 `KnowledgeChunk(category="a", questions="q", answer="x")`，读回 `vectorize_status == "pending"`、`is_key_clause is False`、`vector_id is None`；`test_chunk_pointers_self_reference`：两块互指后读回 `prev_chunk_id` / `next_chunk_id` 正确；`test_staging_and_mined_tables`：插入暂存行默认 `status == "extracted"`，插入 `QaMinedConversation(conversation_id=<已有会话>, batch_no="b", pair_count=0)` 成功。
- [ ] **Step 2: 运行** `uv run pytest tests/db/test_models.py -v` → FAIL。
- [ ] **Step 3: 实现** ORM 模型；`03_knowledge.sql` = spec 附录 A 全文（含 `SET NAMES utf8mb4;`）。
- [ ] **Step 4: 运行** → PASS。
- [ ] **Step 5: 集成测试**（`@pytest.mark.mysql`）`test_kb_init_db_idempotent`：对 Docker MySQL 运行两次 `kb_init_db` 主函数，第二次 `created == []`；三张表存在；`SHOW CREATE TABLE knowledge_chunks` 含 `fk_chunks_prev`。
- [ ] **Step 6: 运行** `make kb-init-db` 然后 `uv run pytest -m mysql -v` → PASS。
- [ ] **Step 7: Commit** `feat: ch03 knowledge tables (DDL, ORM, kb-init-db)`

### Task 3: 结构感知切分器

**Files:**
- Create: `app/knowledge/__init__.py`、`app/knowledge/types.py`、`app/knowledge/chunker.py`
- Test: `tests/knowledge/__init__.py`、`tests/knowledge/test_types.py`、`tests/knowledge/test_chunker.py`

**Interfaces:**
- Produces（`types.py`）：
  - `CATEGORIES: tuple[str, ...]`（Global Constraints 的 12 个）
  - `@dataclass(frozen=True) class ChunkDraft: category: str; questions: str; answer: str; section_path: str | None; content_type: str; is_key_clause: bool; group_key: str`
  - `def vector_text(category: str, questions: str, answer: str) -> str` → `f"{category}\n{questions}\n{answer}"`
  - `def fingerprint(questions: str, answer: str) -> str` → sha256 hex of `normalize(questions) + "\n" + normalize(answer)`，`normalize` = strip、连续空白合为单空格、小写
  - `KEY_CLAUSE_PATTERNS: tuple[re.Pattern, ...]`；`def is_key_clause(text: str) -> bool`
- Produces（`chunker.py`）：`def chunk_markdown(text: str, content_type: str, *, source: str, max_chars: int = 400, overlap_chars: int = 80) -> list[ChunkDraft]`；`group_key = f"{source}#{section_path}"`

规则严格按 spec §6（含用户确认的「超长节一段一块、不合并」）。补充决定：
- 节的切分单元序列 = 正文按空行分段；连续的表格行（以 `|` 开头且第二行是 `|---` 分隔行）组成一个表格单元；列表项（`- ` / `* ` / `1. ` 开头的连续行）属于其所在段落，不单独切。
- 句子切分正则：在 `[.?!。？！]` 后接空白或行尾处断，且不在数字小数点（`4.99`）处断。
- 重叠只加在**同一节内由同一段落按句切出的相邻块之间**和**同一节内相邻段落块之间**；表格块前后都不加。
- `category`：节路径去掉最后一级后用 ` > ` 连接；顶层节（只有一级标题）`category` = 该一级标题。`content_type="faq"` 时最低一级标题是问法，` | ` 分隔多问法 → `questions` 用 `\n` 连接，`section_path` 用第一个问法。
- 无标题的前言段落：`section_path` = 文件第一个一级标题，`questions` = 该标题。

- [ ] **Step 1: 写失败测试**（`test_types.py`）`test_fingerprint_normalizes`：`fingerprint(" How  Much? ", "A\n b") == fingerprint("how much?", "a b")`；`test_vector_text_order`：`vector_text("c","q","a") == "c\nq\na"`；`test_is_key_clause`：`"Return within 30 days of delivery."`、`"Accidental damage is not covered."`、`"Standard delivery costs 4.99 USD."` 为 True，`"We love our customers."` 为 False。
- [ ] **Step 2: 写失败测试**（`test_chunker.py`，每条用内联 Markdown 字符串）：
  - `test_short_section_is_one_chunk`：`# Returns\n## Return Window\nYou can return items within 30 days.` → 1 块，`questions == "Return Window"`，`category == "Returns"`，`section_path == "Returns > Return Window"`，`is_key_clause is True`
  - `test_nested_headings_category_path`：`# A\n## B\n### C\ntext.` → `category == "A > B"`、`section_path == "A > B > C"`
  - `test_long_section_one_chunk_per_paragraph_no_merge`：一节含 3 段、每段 150 字符、总长 > 400 → 恰好 3 块，每块 `answer` 以对应段落开头（重叠前缀除外）结尾完全相同，`questions` 都是节标题
  - `test_long_paragraph_split_at_sentences`：单段 900 字符、句子长 60–120 → 每块 `len(answer) <= 400 + 80`，且每块 `answer` 以句末标点结尾
  - `test_overlap_is_whole_sentences`：上一用例中第 2 块起，`answer` 开头的重叠部分是上一块的最后 1 句或几句完整句子（`prev.answer.endswith(overlap_prefix)`），且重叠长度 ≤ 80
  - `test_no_overlap_when_no_sentence_fits`：上一块末句长 120 字符 → 下一块不带重叠
  - `test_decimal_not_sentence_boundary`：`"Costs 4.99 USD. Free over 50 USD."` 只断成 2 句
  - `test_small_table_one_chunk`：3 行表格 → 1 块，`answer` 含表头与分隔行
  - `test_large_table_split_by_rows_with_header`：40 行表格（总长 > 400）→ 多块，每块 `answer.splitlines()[0]` 是表头、`[1]` 是分隔行，所有数据行恰好出现一次，无块超 400（单行超长除外）
  - `test_table_chunks_have_no_overlap`：表格块数据行集合两两不相交
  - `test_pipe_in_prose_is_not_a_table`：`"Pay by card | PayPal is also fine."` 作为普通段落，不按表格处理
  - `test_bullet_list_kept_whole_within_paragraph`：含 4 个列表项、总长 < 400 的段落 → 1 块且 4 项都在
  - `test_faq_multi_questions`：`content_type="faq"`，`## Delivery\n### What are the delivery charges? | How much is postage?\nStandard delivery costs 4.99 USD.` → `questions == "What are the delivery charges?\nHow much is postage?"`、`category == "Delivery"`
  - `test_group_key_shared_within_section`：同一节切出的多块 `group_key` 相同，不同节不同
- [ ] **Step 3: 运行** `uv run pytest tests/knowledge -v` → FAIL。
- [ ] **Step 4: 实现** `types.py`、`chunker.py`。
- [ ] **Step 5: 运行** → PASS；`uv run pytest` 全绿。
- [ ] **Step 6: Commit** `feat: structure-aware markdown chunker`

### Task 4: 嵌入器与向量库

**Files:**
- Create: `app/knowledge/embedder.py`、`app/knowledge/vector_store.py`、`tests/knowledge/fakes.py`、`scripts/download_model.py`
- Modify: `Makefile`（`kb-model`）
- Test: `tests/knowledge/test_fakes.py`、`tests/knowledge/test_real_backends.py`（marker `gpu` / `milvus`）

**Interfaces:**
- Produces（`embedder.py`）：`class Embedder(Protocol): dim: int; def encode(self, texts: list[str]) -> list[list[float]]`（同步、返回 L2 归一化向量）；`class BgeM3Embedder`（`__init__(self, model_dir: str, device: str, hf_home: str, batch_size: int = 32, max_length: int = 512)`，构造时先 `os.environ.setdefault("HF_HOME", hf_home)` 再导入 FlagEmbedding；`devices=[device if device != "cuda" else "cuda:0"]`；模型目录不存在时抛 `FileNotFoundError("Run `make kb-model` first ...")`；`dim = 1024`）。
- Produces（`vector_store.py`）：`class KnowledgeUnavailableError(Exception)`；`class VectorStore(Protocol): def ensure_collection(self) -> None; def upsert(self, ids: list[int], vectors: list[list[float]]) -> None; def search(self, vector: list[float], limit: int) -> list[tuple[int, float]]; def delete(self, ids: list[int]) -> None; def count(self) -> int; def drop(self) -> None`；`class MilvusVectorStore(uri: str, collection: str, dim: int)`：方法见「已核实」，`upsert` 后 `flush`，`count` 用 `get_collection_stats()["row_count"]`（集合不存在返回 0），`search` 集合不存在返回 `[]`；任何 pymilvus 连接 / RPC 异常包成 `KnowledgeUnavailableError`。客户端懒连接（首次调用时创建），连接失败也包成 `KnowledgeUnavailableError`。
- Produces（`fakes.py`）：`FakeEmbedder(dim: int = 64, aliases: dict[str, str] | None = None)`：对每个文本小写分词，`aliases` 把词映射到同义根（如 `{"postage": "delivery", "shipping": "delivery"}`），词袋哈希到 dim 维再归一化（确定性、同义词共享维度）；记录 `calls: list[list[str]]`。`FakeVectorStore`：内存 dict 实现协议，余弦相似度，`fail: bool` 置 True 时所有方法抛 `KnowledgeUnavailableError`，`fail_on_upsert_call: int | None` 第 N 次 upsert 抛（写入前）。
- Produces：`uv run python scripts/download_model.py` → `snapshot_download("BAAI/bge-m3", local_dir=settings.embedding_model_dir, allow_patterns=["*.json","pytorch_model.bin","*.pt","sentencepiece.bpe.model","1_Pooling/*"])`，`HF_HOME` 取配置；`make kb-model` 调它。

- [ ] **Step 1: 写失败测试** `test_fake_embedder_aliases_make_synonyms_close`：`cos(encode(["postage"]), encode(["delivery charges"])) > cos(encode(["postage"]), encode(["payment methods"]))`；`test_fake_embedder_normalized`；`test_fake_store_upsert_idempotent`：同 id upsert 两次 `count() == 1`；`test_fake_store_search_order`；`test_fake_store_fail_raises`。
- [ ] **Step 2: 运行** → FAIL；**Step 3: 实现** fakes 与两个真实后端；**Step 4: 运行** → PASS。
- [ ] **Step 5: 写真实后端测试** `test_bge_m3_encodes_on_gpu`（`gpu`）：`dim == 1024`、范数 ≈ 1、`encode(["shipping fee"])` 对 delivery 文本的分数 > 对 payment 文本；`test_milvus_roundtrip`（`milvus`，用临时集合名 `knowledge_test_<uuid>`，测试结束 drop）：upsert 3 条 → `count() == 3` → 再 upsert 同 id → 仍 3 → `search` 首条 id 正确、分数 ∈ (0, 1] → delete 1 条 → `count() == 2`；`test_milvus_down_raises_unavailable`（`milvus`，uri 指向 `http://127.0.0.1:1`）→ `KnowledgeUnavailableError`。
- [ ] **Step 6: 运行** `make kb-model` 然后 `uv run pytest -m "gpu or milvus" tests/knowledge/test_real_backends.py -v` → PASS；`uv run pytest`（默认排除这两个 marker：在 `addopts` 里加 `-m "not mysql and not milvus and not gpu"`，`test-mysql` 目标改为显式 `-m mysql`）全绿。
- [ ] **Step 7: Commit** `feat: BGE-M3 embedder, Milvus vector store and test fakes`

### Task 5: 文档入库（指纹去重 + 前后指针）

**Files:**
- Create: `app/knowledge/ingest.py`
- Test: `tests/knowledge/test_ingest.py`

**Interfaces:**
- Consumes: `ChunkDraft`、`fingerprint`（Task 3）；ORM（Task 2）。
- Produces: `@dataclass class IngestResult: inserted: int; duplicates: int; chunk_ids: list[int]`；`async def existing_fingerprints(session: AsyncSession) -> set[str]`；`async def ingest_drafts(session_factory, drafts: list[ChunkDraft]) -> IngestResult`：一个事务内——算库内指纹集合 → 过滤重复（含本批内部重复）→ INSERT（`vectorize_status="pending"`）→ `flush` 拿 id → 按 `group_key` 分组、组内按原顺序回填 `prev_chunk_id` / `next_chunk_id` → commit。任何异常整体回滚。

- [ ] **Step 1: 写失败测试**（`session_factory` fixture，SQLite）：`test_ingest_inserts_pending`；`test_ingest_skips_existing_fingerprint`（同一批 drafts 入两次，第二次 `inserted == 0, duplicates == n`）；`test_ingest_dedupes_within_batch`；`test_ingest_links_pointers_within_group_only`（2 组各 2 块：组内互指、组间 None）；`test_ingest_rolls_back_on_error`（monkeypatch 让回填指针时抛错 → 表为空）；`test_second_ingest_adds_only_new_chunk`（改一段正文后重入：`inserted == 1`）。
- [ ] **Step 2: 运行** → FAIL；**Step 3: 实现**；**Step 4: 运行** → PASS。
- [ ] **Step 5: Commit** `feat: idempotent chunk ingestion with fingerprints and pointers`

### Task 6: 向量化与对账

**Files:**
- Create: `app/knowledge/vectorize.py`
- Test: `tests/knowledge/test_vectorize.py`

**Interfaces:**
- Consumes: `Embedder`、`VectorStore`（Task 4）、`vector_text`（Task 3）。
- Produces: `@dataclass class VectorizeResult: processed: int; remaining: int`；`async def vectorize_pending(session_factory, embedder: Embedder, store: VectorStore, *, batch_size: int = 32, limit: int | None = None) -> VectorizeResult`（循环：按 id 升序取 ≤ `min(batch_size, 剩余 limit)` 条 pending → `asyncio.to_thread(embedder.encode, texts)` → `asyncio.to_thread(store.upsert, ids, vecs)` → 一个事务把这批置 `vector_id=str(id), vectorize_status="done"`；开头调用一次 `ensure_collection`）；`@dataclass class KbStatus: total: int; pending: int; done: int; key_clauses: int; milvus_count: int | None; consistent: bool`；`async def kb_status(session_factory, store) -> KbStatus`（`store.count()` 抛 `KnowledgeUnavailableError` 时 `milvus_count=None, consistent=False`；`consistent = pending == 0 and done == milvus_count`）。

- [ ] **Step 1: 写失败测试**：`test_vectorize_marks_done_and_upserts`；`test_vector_text_used`（`FakeEmbedder.calls` 里是 `vector_text(...)`）；`test_limit_stops_early`（10 块 `limit=4` → `processed == 4, remaining == 6`）；`test_rerun_picks_up_remaining`（接上：再跑无 limit → `remaining == 0`，`store.count() == 10`）；`test_crash_after_upsert_before_mark_done_reruns_cleanly`（monkeypatch 标记 done 的函数第一次抛 → 异常向外抛、该批仍 pending、`store.count()` 已含该批；重跑后 `done == 10 == store.count()`）；`test_upsert_failure_leaves_pending`（`fail_on_upsert_call=1`）；`test_status_consistent` / `test_status_when_store_down`。
- [ ] **Step 2: 运行** → FAIL；**Step 3: 实现**（「标记 done」抽成模块级 `async def _mark_done(session_factory, ids)` 以便测试注入故障）；**Step 4: 运行** → PASS。
- [ ] **Step 5: Commit** `feat: resumable vectorization with dual-write status`

### Task 7: 知识材料（数据任务，用预览验证替代 TDD）

**Files:**
- Create: `data/kb/returns-policy.md`（policy）、`data/kb/product-faq.md`（faq）、`data/kb/after-sales-manual.md`（manual）、`data/kb/product-specs.md`（spec）
- Create: `scripts/kb_preview.py`（打印每份材料：类型、字符、行、块数、关键条款数、是否有表格拆分；`--show <file>` 打印逐块）
- Test: `tests/knowledge/test_kb_materials.py`

内容要求（英文，Acme Store）：
- `product-faq.md`：一级标题 `Shopping FAQ`，二级标题为分类（与 `CATEGORIES` 同名，如 `## Delivery`），三级标题为问法（` | ` 分隔多问法）。包含原 12 条 FAQ（问答原文不改），并为每条补 1–2 个真实换说法；运费条目问法至少含 `How much is postage?`、`How much does shipping cost?`、`What are the delivery charges?`。
- `returns-policy.md`：至少 6 节，其中一节正文 > 400 字符且有 ≥ 3 段（触发一段一块），一节单段 > 400 字符（触发按句切）。
- `after-sales-manual.md`：含一张 ≥ 25 行的「Regional delivery fees and times」表格（总长 > 400，触发按行切）。
- `product-specs.md`：≥ 10 节商品规格，含一张小表格（不拆）。
- 文件开头第一行用 HTML 注释声明类型：`<!-- content_type: faq -->`；材料清单与建库按此读取类型（缺失则报错）。

- [ ] **Step 1: 写测试** `test_materials_declare_type`；`test_each_material_chunks`（四份都能切、块数 > 0、无块 `answer` 为空）；`test_after_sales_table_split_with_headers`（该文件存在 ≥ 2 个表格块且每块首行为表头）；`test_returns_policy_triggers_paragraph_and_sentence_split`；`test_faq_postage_question_present`（存在 `questions` 含 `postage` 且 `category` 以 `Shopping FAQ > Delivery` 或 `Delivery` 结尾的块）。
- [ ] **Step 2: 运行** → FAIL（文件不存在）；**Step 3: 写材料与 `kb_preview.py`**；**Step 4: 运行** → PASS；`uv run python scripts/kb_preview.py` 输出四行清单，人工核对 `--show data/kb/after-sales-manual.md` 无半截句、每个表格块带表头，把输出贴进 dev-notes。
- [ ] **Step 5: Commit** `feat: ch03 knowledge base source documents`

### Task 8: 在线检索接入 `query_faq`

**Files:**
- Create: `app/knowledge/retriever.py`
- Modify: `app/tools/definitions/faq.py`、`app/tools/registry.py`、`app/services/chat_service.py`、`app/api/deps.py`、`app/main.py`、`app/api/routes/health.py`、`evals/harness.py`、`evals/run_postage_probe.py`
- Test: `tests/knowledge/test_retriever.py`、`tests/tools/test_faq_tool.py`（重写）、`tests/tools/test_registry.py`、`tests/api/test_health.py`、`tests/api/conftest.py`

**Interfaces:**
- Consumes: `Embedder`、`VectorStore`、`KnowledgeUnavailableError`（Task 4）。
- Produces: `@dataclass(frozen=True) class RetrievedChunk: id: int; category: str; questions: str; answer: str; section_path: str | None; content_type: str | None; is_key_clause: bool; score: float`；`class KnowledgeRetriever(session_factory, embedder: Embedder, store: VectorStore, *, top_k: int, min_score: float)`，`async def search(self, query: str, *, top_k: int | None = None, min_score: float | None = None) -> list[RetrievedChunk]`（编码与搜索走 `asyncio.to_thread`；过滤 `score < min_score`；按 id 回查且只要 `done` 行；保持分数顺序）。
- Modify: `ToolContext` 增加 `knowledge: Any = None`（放在最后、带默认值，现有构造不变）；`ChatService.__init__` 增加关键字参数 `knowledge: KnowledgeRetriever | None = None` 并传入 `ToolContext`；registry 把 `KnowledgeUnavailableError` 加入可重试异常，耗尽后返回 `_UNAVAILABLE`。
- Modify: `query_faq` 实现：`chunks = await context.knowledge.search(keyword, top_k=min(context.knowledge.top_k, context.max_results))`（`KnowledgeRetriever` 暴露只读属性 `top_k`）；映射 `question = questions.splitlines()[0]`；`truncated` 恒 False，无 `hint`；空结果文案不变。docstring 不变。
- Produces（deps）：`get_embedder() -> BgeM3Embedder`、`get_vector_store() -> MilvusVectorStore`、`get_retriever() -> KnowledgeRetriever`（均 `lru_cache`）；`get_chat_service` 传 `knowledge=get_retriever()`。`lifespan`：`settings.kb_preload` 为 True 时 `await asyncio.to_thread(get_embedder)` 预热（失败即启动失败）；关闭时不需要额外清理。`/health` 返回 `{"status": "ok", "knowledge": "ok" | "unavailable" | "not_loaded"}`：`get_vector_store` 尚未创建过（`cache_info().currsize == 0`）→ `"not_loaded"`；否则 `asyncio.to_thread(store.count)` 成功 → `"ok"`，抛 `KnowledgeUnavailableError` → `"unavailable"`。`status` 恒为 `"ok"`（聊天页靠它判断在线，语义不变）。
- `tests/api/conftest.py` 的 `_clear_caches` 加入三个新 `cache_clear`，`make_env` 覆盖 `get_retriever` 为 fake 版 retriever；`ChatService` 构造传 `knowledge=<fake retriever>`。
- `evals/harness.py`：`build_eval_stack(settings, knowledge=None)`；`run_tool_eval` 不传（fake/None 即可，因为只跑首调）；`run_postage_probe.py` 构造真实 `BgeM3Embedder` + `MilvusVectorStore` + `KnowledgeRetriever`，并把 harness 的 SQLite 换成 `settings.database_url`（检索需要 MySQL 里的 done 行）。

- [ ] **Step 1: 写失败测试**（`test_retriever.py`，SQLite + fakes，用 Task 5/6 函数灌数据）：`test_retriever_returns_semantic_match`（aliases 让 `postage` 命中 delivery 块）；`test_retriever_min_score_filters`；`test_retriever_drops_ids_not_done_in_mysql`（store 里多一个 MySQL 中为 pending 的 id 和一个 MySQL 不存在的 id → 都不返回）；`test_retriever_store_down_raises`。
- [ ] **Step 2: 重写** `tests/tools/test_faq_tool.py`：`make_ctx` 带 `knowledge=<fake retriever>`；`test_faq_postage_now_hits`（`items[0]["question"]` 是运费条目第一问法）；`test_faq_items_shape_unchanged`（键集合 == `{"question","answer","category"}`、`truncated is False`、无 `hint`、可 `json.dumps`）；`test_faq_no_match_message`（库空 → 原空结果 dict 完全相等）；保留 `test_faq_rejects_non_english_or_long`；`test_faq_respects_max_results`（`max_results=1` → 最多 1 条）。`test_registry.py` 加 `test_knowledge_unavailable_is_retried_then_unavailable`（假工具抛 `KnowledgeUnavailableError`，`max_retries=1` → 调用 2 次，error 为 unavailable 文案）；`test_faq_tool.py` 加 `test_faq_store_down_returns_unavailable`。`test_health.py` 加 `knowledge` 字段断言。
- [ ] **Step 3: 运行** `uv run pytest tests/knowledge/test_retriever.py tests/tools tests/api -v` → FAIL。
- [ ] **Step 4: 实现** 以上改动；删除不再使用的 `test_faq_postage_misses`、`test_faq_truncation`（契约里 truncated 恒 False 已由新测试钉住）。`FaqRepository` 与其测试保留。
- [ ] **Step 5: 运行** `uv run pytest` 全绿（ch02 全部测试含 `tests/services/test_chat_service.py` 不回归）。
- [ ] **Step 6: Commit** `feat: query_faq uses BGE-M3 vector retrieval`

### Task 9: 对话挖掘

**Files:**
- Create: `app/knowledge/mining.py`、`app/prompts/mining.py`、`data/kb/history_seed.sql`
- Test: `tests/knowledge/test_mining.py`

**Interfaces:**
- Consumes: `CATEGORIES`、`ChunkDraft`、`is_key_clause`（Task 3）；`ingest_drafts`（Task 5）；`Embedder`（Task 4）。
- Produces（schema，放 `mining.py`）：`class MinedPair(BaseModel): question: str; answer: str; category: Literal[*CATEGORIES]; source_conversation_id: int`；`class MinedPairs(BaseModel): pairs: list[MinedPair]`；`@dataclass class Transcript: conversation_id: int; lines: list[tuple[str, str]]`（`("user"|"assistant", text)`）。
- Produces：`Extractor = Callable[[list[Transcript]], Awaitable[list[MinedPair]]]`；`def build_llm_extractor(model: BaseChatModel, method: str) -> Extractor`（`MINING_PROMPT | model.with_structured_output(MinedPairs, method=method)`，丢弃 `source_conversation_id` 不在本批的 pair）。
- Produces：`async def seed_history(session_factory, sql_path: Path) -> int`（已有 `user_id LIKE 'seed-history-%'` 的会话则返回 0，否则执行 SQL 返回插入会话数）；`@dataclass class ExtractResult: batches: int; conversations: int; pairs: int; failed_batches: int`；`async def extract_pending_conversations(session_factory, extractor: Extractor, *, batch_size: int, now: Callable[[], datetime] = utcnow) -> ExtractResult`（选会话规则见 spec §8.2；每批：调 extractor → 一个事务写暂存行 + 本批每个会话一行 `QaMinedConversation(pair_count=该会话 pair 数)`；extractor 抛异常则该批不写任何东西，`failed_batches += 1`，继续下一批）；`@dataclass class DedupeResult: kept: int; discarded: int; inserted: int`；`async def dedupe_and_promote(session_factory, embedder: Embedder, *, threshold: float) -> DedupeResult`（spec §8.3，一个事务；被丢弃行问法合并进保留行，最多 5 条，按出现顺序去重；入库 `content_type="mined"`、`section_path=None`、`is_key_clause=is_key_clause(answer)`、`group_key=f"mined#{staging_id}"`，经 `ingest_drafts` 同一事务语义——为此 `ingest.py` 抽出 `async def ingest_drafts_in_session(session, drafts) -> IngestResult`，`ingest_drafts` 调它）；`async def repromote_kept(session_factory) -> IngestResult`（把全部 kept 行重新入库，供重建用）。
- Prompt（`app/prompts/mining.py`）：`MINING_PROMPT: ChatPromptTemplate`，变量 `{transcripts}`、`{categories}`；要点：只抽可复用的店铺通用知识；排除个人订单状态、物流单号、闲聊、无答案的问题；`answer` 只能改写客服原话、不编造；每条带 `source_conversation_id`；无可抽内容返回空列表。

- [ ] **Step 1: 写失败测试**（SQLite，fake extractor = 按会话 id 返回预设 pairs 的 async 函数）：`test_seed_history_idempotent`；`test_extract_writes_staging_and_marks_mined`；`test_zero_pair_conversation_marked_and_skipped_next_time`；`test_mined_conversation_is_not_reextracted`（Review Focus 5）；`test_failed_batch_writes_nothing_and_retries_next_run`；`test_tool_only_and_empty_conversations_skipped`；`test_dedupe_discards_similar_and_merges_questions`（aliases 让 postage/shipping cost/delivery fee 同义 → 1 kept、2 discarded，kept 的 `questions` 三行）；`test_dedupe_against_existing_chunk`（库里已有运费块 → 新抽出的运费问答 discarded、inserted 0）；`test_dedupe_rerun_does_not_duplicate`；`test_repromote_kept_after_truncate`；`test_llm_extractor_drops_foreign_conversation_ids`（用 `RunnableLambda` 假结构化输出）。
- [ ] **Step 2: 运行** → FAIL；**Step 3: 实现** mining、prompt、`ingest_drafts_in_session` 抽取；**Step 4: 运行** → PASS。
- [ ] **Step 5: 写种子** `history_seed.sql`：30 段会话（`user_id` = `seed-history-01`…`30`），含 4 组同义运费 / 退货时限 / 退款时长 / 发票问题、6 段订单状态查询、4 段闲聊、2 段客服答不上来；全部英文；用 `INSERT INTO conversations (id, ...)` 显式 id 区间 `900001`–`900030` 避免与真实会话冲突。
- [ ] **Step 6: 挖掘 Prompt 评估（替代 TDD 红绿）** 写 `evals/kb_mining_cases.jsonl`（8 段标注对话：`expect` = 应抽出的问题要点列表，`forbid` = 不该出现的内容如订单号）与 `evals/run_kb_mining_eval.py`（真实 LLM，报每段命中 / 漏抽 / 误抽）；`make eval-kb-mining`；目标：应抽要点命中 ≥ 90%、误抽 0；不达标改 Prompt 重跑，过程与结果记 dev-notes。
- [ ] **Step 7: Commit** `feat: conversation mining job with staging and dedupe`

### Task 10: `KnowledgeService` 门面与 CLI

**Files:**
- Create: `app/knowledge/service.py`、`app/knowledge/cli.py`
- Modify: `Makefile`、`app/api/deps.py`（`get_knowledge_service`）
- Test: `tests/knowledge/test_service.py`、`tests/knowledge/test_cli.py`

**Interfaces:**
- Produces: `@dataclass class MaterialInfo: path: str; content_type: str; chars: int; lines: int; chunks: int; key_clauses: int; table_split: bool`；`class KbBusyError(Exception)`；`class KnowledgeService(session_factory, embedder, store, settings, *, extractor: Extractor | None)`，方法（长任务方法都在进程内 `asyncio.Lock` 下运行，锁已被占用时**立即**抛 `KbBusyError`）：
  - `def list_materials(self) -> list[MaterialInfo]`；`def preview_file(self, path: str) -> list[ChunkDraft]`；`async def preview_text(self, text: str, content_type: str) -> list[tuple[ChunkDraft, bool]]`（bool = 与库内指纹重复）
  - `async def build_docs(self) -> IngestResult`（汇总全部材料 + `data/kb/manual/*.md`）
  - `async def add_manual(self, text: str, content_type: str, *, vectorize: bool) -> IngestResult`（先写 `data/kb/manual/<UTC %Y%m%dT%H%M%S>-<content_type>.md`，首行类型注释，再入库；`inserted == 0` 时删除刚写的文件）
  - `async def vectorize(self, limit: int | None = None) -> VectorizeResult`；`async def status(self) -> KbStatus`
  - `async def seed_history(self) -> int`；`async def mine(self) -> tuple[ExtractResult, DedupeResult]`（`extractor` 为 None 抛 `RuntimeError`）；`async def mining_status(self) -> dict`（`extracted/kept/discarded/batches/mined_conversations/empty_conversations`）；`async def staging_rows(self, limit: int = 200) -> list[dict]`
  - `async def search(self, query: str, top_k: int) -> list[RetrievedChunk]`（`min_score=0`，自测显示全部分数）
  - `async def rebuild(self) -> dict`（spec §7.3：drop → `DELETE FROM knowledge_chunks`（先把指针置 NULL）→ `build_docs` → `repromote_kept` → `vectorize`）
- Produces（CLI）：`python -m app.knowledge.cli {preview [--show FILE] | build | vectorize [--limit N] | status | seed-history | mine [--seed] | rebuild --yes}`；退出码：成功 0、`KbBusyError` 3、`KnowledgeUnavailableError` 4（打印 "Milvus is not reachable at <uri>. Is Docker running? (`make db-up`)"）。
- Makefile：`kb-preview`、`kb-build`、`kb-vectorize`、`kb-status`、`kb-mine`（`mine --seed`）、`kb-rebuild`（`rebuild --yes`）、`kb-init-db`、`kb-model`；`help` 补齐。

- [ ] **Step 1: 写失败测试**（fakes + `tmp_path` 作为 `kb_docs_dir`）：`test_list_materials_counts`；`test_preview_text_marks_duplicates`；`test_add_manual_writes_file_and_ingests`；`test_add_manual_duplicate_removes_file`；`test_rebuild_restores_docs_manual_and_mined`（先 build + add_manual + 挖掘入库 → rebuild → 三类块都在、全部 done、`store.count() == total`）；`test_concurrent_long_task_raises_busy`；`test_cli_status_exit_code_when_store_down`（CLI 主函数接受注入的 service 工厂）。
- [ ] **Step 2: 运行** → FAIL；**Step 3: 实现**；**Step 4: 运行** → PASS。
- [ ] **Step 5: 真实冒烟**（Docker + GPU）：`make kb-init-db`、`make kb-build`、`make kb-vectorize`、`make kb-status` → 显示 `pending 0`、`done == milvus`；`make kb-mine` 跑通并输出 kept / discarded；输出贴 dev-notes。
- [ ] **Step 6: Commit** `feat: knowledge service facade and kb CLI`

### Task 11: `/api/kb` 接口与 `/kb` 管理页

**Files:**
- Create: `app/api/routes/kb.py`、`app/web/kb.html`
- Modify: `app/main.py`（`include_router(kb.router)`；`/kb` → `kb.html`：StaticFiles 已 `html=True`，用 `/kb` 路由返回 `FileResponse`，放在 mount 之前）
- Test: `tests/api/test_kb.py`

**Interfaces:**
- Consumes: `KnowledgeService`（Task 10）经 `Depends(get_knowledge_service)`。
- Produces（全部 JSON，前缀 `/api/kb`）：`GET /status` → `KbStatus` 字段 + `mining_status`；`GET /materials`；`GET /materials/preview?path=` → 块列表（`path` 必须在 `list_materials()` 结果里，否则 404）；`POST /build`；`POST /vectorize {"limit": int | null}`；`POST /preview {"text","content_type"}`；`POST /manual {"text","content_type","vectorize": bool}`；`POST /seed-history`；`POST /mine`；`GET /staging?limit=`；`POST /search {"query","top_k"}`（`top_k` 1–20，`query` 1–200 字符）；`POST /rebuild {"confirm": "REBUILD"}`（不等于时 422）。错误映射：`KbBusyError` → 409 `{"detail": "Another knowledge-base job is running."}`；`KnowledgeUnavailableError` → 503 `{"detail": "Milvus is not reachable."}`；`content_type` 限 `faq|policy|manual|spec`（422）。长任务响应附 `log: list[str]`（该任务的结果摘要行，与 CLI 输出同一函数生成）。
- 页面：spec §10 六个区块；沿用 `index.html` 的 CSS 变量与暗色模式；英文 UI；无构建工具、纯原生 JS；每个长任务按钮运行时禁用并显示 Running…；`rebuild` 用 `confirm()` 二次确认；检索自测预置按钮 `postage`、`shipping cost`、`refund time`、`warranty`；概览「一致 / 不一致」用 `consistent` 字段。

- [ ] **Step 1: 写失败测试**（TestClient + 覆盖 `get_knowledge_service` 为 fakes 版）：`test_status_shape`；`test_materials_preview_rejects_unknown_path`；`test_manual_then_search`；`test_vectorize_limit`；`test_busy_returns_409`；`test_store_down_returns_503`；`test_rebuild_requires_confirm`；`test_kb_page_served`（`GET /kb` 200、`text/html`、含 `Knowledge Base`）。
- [ ] **Step 2: 运行** → FAIL；**Step 3: 实现** 路由与页面；**Step 4: 运行** → PASS。
- [ ] **Step 5: 浏览器验证**（`make dev`，内置浏览器）：打开 `/kb`，六个区块渲染、点「Preview」看切块、手工录入一段两节文本 → 入库 → 再预览两块都标 Duplicate、检索自测 `postage` 返回运费块；暗色模式与 375px 宽度无横向滚动；控制台无错误。截图贴 dev-notes。
- [ ] **Step 6: Commit** `feat: knowledge base admin API and /kb page`

### Task 12: 检索评估与阈值校准（评估任务）

**Files:**
- Create: `evals/kb_retrieval_cases.jsonl`、`evals/run_kb_eval.py`、`evals/run_kb_dedup_probe.py`
- Modify: `Makefile`（`eval-kb`、`eval-kb-mining`）、`app/core/config.py` / `.env.example`（写回校准后的默认值）

**Interfaces:**
- `kb_retrieval_cases.jsonl`：每行 `{"query": "<模型会提炼出的英文关键词>", "expect_section": "<期望命中块的 section_path 片段>"}`，≥ 20 条，其中 ≥ 8 条是换说法（postage / shipping cost / carriage fee / send it back / money back / broken on arrival 等）；另 ≥ 4 条 `{"query": ..., "expect_section": null}` 为库外问题（如 `stock price`、`weather`）。
- `run_kb_eval.py`：用真实 `KnowledgeService.search(top_k=5, min_score=0)`，报 Recall@1、Recall@5、MRR；对 0.30–0.70 每 0.05 的阈值，报「库内问题 Top-1 仍保留率」与「库外问题被挡住率」，打印推荐阈值（库内 Top-1 保留率 ≥ 95% 前提下库外挡住率最高者）。
- `run_kb_dedup_probe.py`：在种子对话挖出的暂存行上，对 0.80–0.95 每 0.01 的阈值，报与 `history_seed.sql` 注释里标注的「应合并组」一致的比例，推荐阈值。

- [ ] **Step 1: 写评估集与脚本，跑基线**（`KB_MIN_SCORE=0.45`、`KB_DEDUP_THRESHOLD=0.88`），记录 Recall@5 / MRR。目标：Recall@5 ≥ 90%，`postage` 类换说法全部 Top-3 命中运费块。
- [ ] **Step 2: 不达标时** 只允许调整：FAQ 问法覆盖、`KB_CHUNK_MAX_CHARS`、阈值；不换模型、不加混合检索（spec 非目标）。每次调整重跑并在 dev-notes 记一行「改了什么 → 指标」。
- [ ] **Step 3: 写回** 推荐阈值到 `Settings` 默认值与 `.env.example`；更新 `tests/core/test_config.py` 默认值断言；`uv run pytest` 全绿。
- [ ] **Step 4: 回归** `make eval-tool`（ch02 工具选择）通过率不低于 ch02 记录；`uv run python -m evals.run_postage_probe` 5/5 调用 `query_faq` 且 items 非空。
- [ ] **Step 5: Commit** `feat: kb retrieval eval and calibrated thresholds`

### Task 13: 验收演示与文档

**Files:**
- Modify: `scripts/demo.ps1`（新增 ch03 段）、`scripts/payloads/chat_postage.json`（问「How much is postage?」，已存在则复用）、`README.md`、`dev-notes/ch03-demo-output.txt`（新建）

- [ ] **Step 1: 验收 1**：`make dev` 后聊天页问「邮费是多少」（中文提问，模型提炼英文关键词）与「How much is postage?」→ 出现 `query_faq` 标记、回答含 4.99 USD 与 50 USD 包邮；`/kb` 检索自测 `postage` 运费块 Top-1。截图 + SSE 输出存 `dev-notes/ch03-demo-output.txt`。
- [ ] **Step 2: 验收 2**：`make kb-rebuild` → `uv run python -m app.knowledge.cli vectorize --limit 10`（模拟中断）→ `make kb-status` 显示 pending > 0、`consistent: false` → `/kb` 点「Vectorize pending」→ pending 0、done == Milvus、`consistent: true`。再演示 Ctrl+C 中断 `make kb-vectorize` 后重跑同样补齐。命令输出存 demo 文件。
- [ ] **Step 3: README** 改为第 3 章：架构图、命令表、`/kb` 用法、已知限制（已挖会话的新消息不会再挖；`/kb` 无鉴权；dense 单路）。
- [ ] **Step 4: 全量** `uv run pytest`、`uv run pytest -m "mysql or milvus or gpu"`、`make eval-kb` 全部通过，结果贴 dev-notes。
- [ ] **Step 5: Commit** `docs: ch03 acceptance demo and README`
