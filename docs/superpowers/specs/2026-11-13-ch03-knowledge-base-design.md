# Ch03 电商智能客服：知识库与向量语义检索 — 设计 Spec

- 日期：2026-11-13
- 前置：Ch02 Function Calling（`docs/superpowers/specs/2026-11-11-ch02-function-calling-design.md`）已合入 main
- 开发记录：`dev-notes/ch03.md`（每个阶段完成即追记，不许收尾时一次性补）

## 1. 意图与目标

**为什么做**：ch02 验收 3 记录了「邮费」漏召回——模型把「邮费」提炼成 `shipping fee` / `postage`，FAQ 原文写的是 "delivery charges"，LIKE 关键词匹配 100% 落空。本章把 `query_faq` 的内部实现换成向量语义检索，让换了说法的问题也能召回正确知识。

**目标**

1. 离线建库·文档：知识 Markdown 按标题层级做结构感知切分，超长递归切，块间重叠裁到最近句号，大表格按行切且每块复制表头。
2. 离线建库·对话挖掘：一个命令行 job，把历史客服对话分批喂给 LLM 抽问答对 → 暂存表 → 整体去重 → 入库。
3. 落库结构：每条知识 `category + questions + answer` 拼文本做向量化；四类元数据（章节路径、内容类型、关键条款、前后块指针）只存不进向量。
4. 双写：MySQL `knowledge_chunks` 是原文权威源，Milvus 集合 `knowledge` 只存向量；先写 MySQL（pending）再写 Milvus、回填 `vector_id` 并转 done；按主键幂等，中断可重跑。
5. 在线检索：`query_faq` 把入参向量化后到 Milvus 取 Top-K，替换 LIKE 查表；**工具入参、出参契约不变**。
6. 知识库管理页 `/kb`：材料清单与切块预览、手工录入、挖掘暂存表三态、双写对账与补块、检索自测。

**验收**

1. 「邮费是多少」这类换说法的问题，聊天页能召回运费说明并答对（`/kb` 检索自测能看到运费块排在前列）。
2. 故意中断建库任务再重跑，漏向量化（pending）的块被捡起补齐：`/kb` 上 pending 从非零回到 0，且 MySQL done 数 = Milvus 条数。

**非目标（本章不做）**：关键词召回、混合检索（sparse / BM25）、重排；只跑 dense 向量单路。也不做定时调度器本身（job 只提供命令，部署方式由使用者决定）、不做知识的编辑 / 删除 UI（只有重建清库）、不做 `/kb` 鉴权。

**反目标（技术上能跑也算失败）**

- 切出半截句子、表格块丢表头。
- 同一份内容录两遍进了两份（重复入库）。
- MySQL 与 Milvus 对不上账却没有任何地方能看出来、也没有办法补齐。
- 改了 `query_faq` 的入参或出参结构，导致 ch02 的工具选择评估 / 聊天页回归。
- 在 C 盘落任何缓存、模型或临时文件（用户硬约束，见 §3）。

## 2. 技术选型（定死，矛盾或走不通时停下来问用户，不自行换方案）

| 项 | 选型 |
|---|---|
| 嵌入模型 | BGE-M3（`BAAI/bge-m3`），**本机 GPU 进程内加载**（用户选 A），本章只用 dense 向量（1024 维） |
| 嵌入库 | `FlagEmbedding` 的 `BGEM3FlagModel`（方案 1），`use_fp16=True` |
| 向量库 | Milvus **Standalone**（Docker：etcd + minio + milvus），客户端 `pymilvus` |
| 原文权威源 | MySQL 8.4（沿用 ch02 的 Docker MySQL） |
| 切分 | 自写结构感知切分器（方案 1；不用 LangChain text splitters） |
| 抽取 LLM | 沿用 `ChatOpenAI`（`app/core/llm.py`）+ `with_structured_output`，方法沿用 `LLM_STRUCTURED_OUTPUT_METHOD` |
| Web | FastAPI（沿用），`/kb` 为静态页 + JSON 管理接口 |

- 用到 FastAPI、SQLAlchemy、LangChain、pymilvus、FlagEmbedding 的接口前，一律先查 Context7 最新文档并在 dev-notes 记录核对结果。
- **为什么不是 Milvus Lite**：Milvus Lite 官方只支持 Linux / macOS，本项目 API 跑在 Windows 原生 Python 上，只能用 Standalone。
- **GPU 风险**：RTX 5070 Ti（Blackwell，sm_120）需要 CUDA 12.8 版 PyTorch。计划阶段先做一个最小验证（加载 BGE-M3、编码一句、确认在 `cuda` 上）；若 FlagEmbedding 与当前 torch / transformers 版本不兼容，停下来问用户，不自行换 sentence-transformers。

## 3. 硬约束：不碰 C 盘

用户要求所有操作不落 C 盘。已确认 Docker Desktop 数据盘（`F:\DockerData`）和 WSL 发行版都在 F 盘，Milvus 镜像与数据卷天然在 F 盘。另需处理：

| 默认落 C 盘的东西 | 处理 |
|---|---|
| uv 下载缓存（`C:\Users\...\AppData\Local\uv\cache`，torch 约 3GB） | `pyproject.toml` 加 `[tool.uv] cache-dir`，指向 F 盘（如 `F:/caches/uv`） |
| HuggingFace 模型缓存（`~/.cache/huggingface`） | 配置项 `EMBEDDING_MODEL_DIR`（默认 `F:/models/bge-m3`），首次下载到该目录，加载时传本地路径；不改系统 / 用户环境变量 |
| 临时文件、脚本（开发过程中） | 放仓库内 gitignore 的 `.scratch/` |
| PyTorch / transformers 运行时缓存 | 进程启动时在代码里设置 `HF_HOME` 指向 F 盘（只影响本进程） |

## 4. 架构

```
离线（命令行 job，也可从 /kb 页触发同一函数）
  data/kb/*.md ──切分器──► knowledge_chunks (pending) ──向量化──► Milvus knowledge ──► 回填 done
  conversations/messages ──分批 LLM 抽取──► qa_extraction_staging ──整体去重──► knowledge_chunks (pending)

在线
  query_faq(keyword) ──BGE-M3 dense──► Milvus Top-K ──► 按 id 回查 MySQL 原文 ──► 原出参结构
```

新增模块（`app/knowledge/`）：

| 模块 | 职责 |
|---|---|
| `chunker.py` | 纯函数：Markdown → `ChunkDraft` 列表（无 IO，可单测） |
| `embedder.py` | `Embedder` 协议 + `BgeM3Embedder`（FlagEmbedding），批量编码、归一化 |
| `vector_store.py` | `VectorStore` 协议 + `MilvusVectorStore`（建集合、upsert、search、delete、count、drop） |
| `repository.py` | `knowledge_chunks` / `qa_extraction_staging` 的读写 |
| `ingest.py` | 文档入库：切分 → 指纹去重 → 写 MySQL（pending）→ 回填前后块指针 |
| `vectorize.py` | 扫 pending → 编码 → upsert Milvus → 回填 `vector_id` + done |
| `mining.py` | 对话挖掘：选未抽过的会话 → 分批 LLM 抽取 → 暂存 → 整体去重 → 入库 |
| `retriever.py` | 在线检索：编码 → Milvus 搜索 → MySQL 回查原文 |
| `cli.py` | 命令入口（`python -m app.knowledge.cli <preview|build|vectorize|mine|seed-history|rebuild>`） |

单元测试一律用 `FakeEmbedder`（确定性向量）和内存 `FakeVectorStore`，不依赖 GPU / Milvus / LLM；真实链路走带 marker 的集成测试与评估脚本。

## 5. 数据

### 5.1 MySQL DDL

采用用户给出的 ch03 DDL 原文（全文见附录 A），**两处改动**（均经用户同意）：① 新建表 `qa_mined_conversations`（见 8.2，用户选 A）；② `qa_extraction_staging` 加一列（用户选 A）：

```sql
category VARCHAR(255) NOT NULL COMMENT 'LLM 从固定分类表中选出的分类,入库时写入 knowledge_chunks.category',
```

位置在 `answer` 之后。DDL 落 `db/init/03_knowledge.sql`（新库自动执行）；已有数据卷的库用 `make kb-init-db` 补建（表已存在则跳过）。ORM 模型加到 `app/db/models.py`，SQLite 单测与 MySQL 共用。

另：用 `knowledge_chunks` 的现有列无法存「内容指纹」，去重指纹在入库时**现算**（见 5.4），不加列。

### 5.2 字段填法

| 来源 | content_type | category | questions | answer | section_path |
|---|---|---|---|---|---|
| 商品 FAQ（`### 问题` 下是答案） | `faq` | 上级标题路径（如 `Shopping FAQ > Delivery`） | 真实问法（标题本身，多个问法换行） | 答案正文 | 完整路径 |
| 政策 / 手册 / 规格 | `policy` / `manual` / `spec` | 上级标题路径 | 所在章节标题 | 本节正文（或其切片） | 完整路径 |
| 对话挖掘 | `mined` | LLM 从固定分类表选出 | LLM 抽出的用户真实问法 | LLM 抽出的客服答案 | `null` |

- 向量化文本：`f"{category}\n{questions}\n{answer}"`。
- 固定分类表（与文档一级 / 二级标题对齐）：`returns`、`refunds`、`exchanges`、`delivery`、`payment`、`orders`、`warranty`、`invoice`、`gift cards`、`membership`、`products`、`other`。
- `is_key_clause`：正文命中关键条款词表（时效、金额、期限类：`within N days`、`business days`、`deadline`、`not covered`、`non-refundable`、`must`、数字 + 金额单位等，词表放配置常量）即为 1。规则对文档、手工录入、挖掘结果一视同仁。
- `prev_chunk_id` / `next_chunk_id`：同一个**最小标题节**被切成多块时，块间相互指向；不同节之间不连。挖掘结果为 `null`。

### 5.3 Milvus 集合 `knowledge`

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | INT64，主键，`auto_id=False` | = `knowledge_chunks.id` |
| `vector` | FLOAT_VECTOR(1024) | BGE-M3 dense，已归一化 |

- 度量 `COSINE`，索引 `HNSW`（M、efConstruction 取官方推荐默认，计划阶段查 Context7 定）。
- **只存 id + 向量**：原文与元数据回 MySQL 查，保证 MySQL 是唯一权威源。
- `vector_id` 回填 `str(id)`。

### 5.4 指纹去重（借鉴课程做法）

- 指纹 = `sha256(normalize(questions) + "\n" + normalize(answer))`，`normalize` 为去首尾空白、合并连续空白、转小写。
- 入库前现算库内所有块的指纹集合（本章数据量百级，全量算可接受；数据量大了再加列 / 索引，记为后续）。
- 文档入库、手工录入、挖掘入库三条路共用：指纹已存在的块跳过并计数「重复」。这同时实现了「同一份内容录第二遍不会重复入库」和「文档重跑只补新块」。

## 6. 切分器（`chunker.py`）

输入：Markdown 文本 + `content_type`。输出：`ChunkDraft(category, questions, answer, section_path, content_type, is_key_clause, group_key)` 列表，`group_key` 标识同一最小节以便入库后连前后指针。

规则：

1. **按标题层级切（主规则）**：`#`～`####` 建章节树，每个最小节（含正文的叶节点）是一个切分单元，标题进 `questions`、正文进 `answer`；字符上限只是超长节的兜底，不是主切分依据；`section_path` = 标题路径用 ` > ` 连接；`category` = 去掉最后一级的路径（一级标题下的节则为一级标题本身）。
2. **单元 ≤ 上限直接成块**：上限 `KB_CHUNK_MAX_CHARS`，默认 400 字符。
3. **超长节按段落切，不合并**（用户确认）：节超过上限时，在段落边界（空行）切开，**一个段落一块，相邻短段落不合并**；只有单个段落本身超过上限，才按句子（`.?!。？！` 后断）切，句子累积到接近上限成一块；单句仍超限才硬切字符（兜底，正常文档不应触发）。切出的每块共用该节的标题（`questions`）、`category`、`section_path`，并以前后指针串联。
4. **块间重叠**：后一块开头带上前一块末尾 `KB_CHUNK_OVERLAP_CHARS`（默认 80）字符以内的内容，**向后裁到最近的句子边界**，保证重叠部分是完整句子；若 80 字符内找不到完整句子，则不加重叠（宁缺不留半截话）。
5. **表格**：Markdown 表格是原子单元，不按句子切。整表 ≤ 上限时作为一块；超限按行切，每块 = 表头行 + 分隔行 + 若干数据行，行数贪心填到上限；单行超限也保留整行（不截断）。表格块不加重叠。
6. 段落与表格混排的节：先按段落 / 表格分成单元序列，段落走规则 3–4，表格走规则 5。
7. **FAQ 文档**：`content_type=faq` 时，最低一级标题视为问法，其正文为答案；标题行里用 ` | ` 分隔的多个问法拆成多行写入 `questions`。

## 7. 双写与幂等

### 7.1 文档入库（`ingest`）

每篇文档一个 MySQL 事务：切分 → 过滤指纹已存在的块 → 批量 INSERT（`vectorize_status='pending'`）→ 按 `group_key` 回填 `prev_chunk_id` / `next_chunk_id` → 提交。挂了整篇回滚，重跑等价于首次。

### 7.2 向量化（`vectorize`）

循环：取一批（`KB_VECTORIZE_BATCH`，默认 32）`pending` 行（按 id 升序）→ 拼向量化文本 → 编码 → Milvus **upsert**（主键 = id）→ 在一个 MySQL 事务里把这批更新为 `vector_id=str(id), vectorize_status='done'` → 下一批。

- Milvus 写入后、MySQL 更新前挂掉：该批仍是 pending，重跑时同主键 upsert 覆盖，无重复。
- 支持 `--limit N`：只处理 N 块就退出，**用于验收 2 模拟中断**（也可直接 Ctrl+C）。
- 对账：`/kb` 与 `cli status` 显示 MySQL 总数、pending、done、Milvus `num_entities`（flush 后）。

### 7.3 重建（`rebuild`）

drop Milvus 集合 → 清空 `knowledge_chunks` → 重新 ingest 全部文档（含 `data/kb/manual/` 下的手工录入文件，见 10.3）→ 把暂存表全部 `kept` 行重新插入 `knowledge_chunks`（`content_type='mined'`，经指纹去重）→ vectorize。**不清**暂存表。页面上该按钮二次确认。

（我的判断）手工录入的内容在「录入入库」时同时落一份 Markdown 到 `data/kb/manual/<UTC时间戳>-<content_type>.md`（文件头注明 content_type），作为它的原始来源，因此重建不会丢；该目录纳入 git 管理与否由使用者决定，默认 gitignore 掉。

## 8. 对话挖掘（`mining`）

### 8.1 种子历史对话

`data/kb/history_seed.sql`（不放 `db/init`，按需灌入）：约 30 段英文客服对话写入 `conversations` / `messages`，`user_id` 统一前缀 `seed-history-`。其中故意放 3–4 组「说法不同、语义相同」的问题（如 postage / shipping cost / delivery fee）用于验证去重，以及若干闲聊 / 订单查询等不该抽出知识的对话。`cli seed-history` 幂等：已存在 `seed-history-` 用户的会话则跳过。

### 8.2 抽取

- 选会话：`conversations` 中 id 不在 `qa_mined_conversations` 里的、且至少有一条 user 和一条 assistant 消息的会话。暂存行 `source_ref = "conversation:<id>"` 仅用于溯源。
- `qa_mined_conversations`（用户选 A）：每个会话抽完即记一行（`conversation_id` 主键、`batch_no`、`pair_count`、`mined_at`），**抽出 0 条也记**，保证闲聊 / 订单查询类会话不会被反复送给 LLM。与该批暂存行写入同一事务。`/kb` 显示「已挖 N 个会话，其中 M 个无可用知识」。
- 分批：每批 `KB_MINE_BATCH_SIZE`（默认 10）个会话，`batch_no = "mine-<UTC时间戳>-<序号>"`；只取 `user` / `assistant` 文本消息，跳过 tool 消息。
- LLM：`with_structured_output` 输出 `{"pairs": [{"question", "answer", "category", "source_conversation_id"}]}`；Prompt 要求只抽**可复用的店铺通用知识**（政策、流程、规则），排除个人订单状态、闲聊；`category` 必须在固定分类表内（Pydantic `Literal` 校验）；答案只能来自客服原话，不得编造。
- 抽出的每对写暂存表 `status='extracted'`，一批一个事务。一批 LLM 失败则记录并跳过该批，下次运行重抽（因为这些会话还不在暂存表里）。

### 8.3 整体去重与入库

对全部 `extracted` 行一次性处理（一个 MySQL 事务）：

1. 编码每行 `question`（只用问法，问法相近即视为同一知识）。
2. 与「已 kept 的暂存行 + knowledge_chunks 现有块」做余弦相似度，≥ `KB_DEDUP_THRESHOLD`（默认 0.88，由评估集校准）则 `discarded`。（我的判断）比较对象一律是**问法对问法**：现有块取其 `questions` 的每一行现场编码（百级数据，GPU 上秒级），取最大值；不拿 Milvus 里「category+questions+answer」的全文向量比，两者分数尺度不同。因此去重不依赖 Milvus；
3. 暂存行之间两两比较，按 id 升序保留第一条，其余相似的 `discarded`，并把被丢弃行的问法**合并进保留行的 `questions`**（换行分隔，最多 5 条），丰富真实问法；
4. 保留行 `kept`，同事务插入 `knowledge_chunks`（`content_type='mined'`，pending），再经指纹去重一道。

整个 3–4 步同一事务，挂了重跑不会重复入库。入库后由 vectorize 统一向量化。

### 8.4 命令

`make kb-mine` = seed-history（可选 `--seed`）→ 抽取 → 去重入库 → vectorize。部署 / 定时由使用者自行决定（cron、任务计划、CI 都可），本章不注册任何系统计划任务。

## 9. 在线检索与 `query_faq`

### 9.1 契约（不变）

- 入参：`keyword`，1–3 个英文词（沿用正则与 docstring）。
- 出参：`{"ok": true, "items": [{"question", "answer", "category"}], "truncated": bool[, "hint"]}`；无结果时 `{"ok": true, "items": [], "truncated": false, "message": "No FAQ matched."}`。

### 9.2 实现

1. `keyword` → BGE-M3 dense（`asyncio.to_thread`，不阻塞事件循环）。
2. Milvus 搜索 `limit = KB_TOP_K`（默认 5，且 ≤ `TOOL_MAX_RESULTS`），丢弃分数 < `KB_MIN_SCORE`（默认 0.45，由评估集校准）的结果。
3. 按 id 回查 MySQL，**只取 `done` 行**，保持相似度顺序。
4. 映射：`question` = `questions` 第一行，`answer` = `answer`，`category` = `category`。契约指**结构**不变；`category` 的取值随用户需求变为「上级标题路径」（文档块）或固定分类（挖掘块），这是需求本身规定的。
5. `truncated` 恒为 `false`（Top-K 本身就是截断，不再引导缩小范围），不返回 `hint`。

### 9.3 注入方式

`ToolContext` 新增字段 `knowledge: KnowledgeRetriever`（服务端注入，不进模型 schema）。`get_chat_service` / 评估 harness 负责构造。旧的 `FaqRepository` 与 `faq` 表保留不删，`query_faq` 不再使用；12 条 FAQ 内容并入 `data/kb/product-faq.md`。

### 9.4 生命周期与错误

- FastAPI lifespan 启动时加载 BGE-M3（约数秒）并连接 Milvus；模型加载失败则启动失败（fail fast）。Milvus 连不上不阻止启动，`query_faq` 走 registry 现有错误路径返回 "temporarily unavailable"（Milvus 连接异常在工具内转换为 registry 可重试的异常类型）。
- `/health` 增加 `knowledge` 字段（`ok` / `unavailable`），不改变现有 `status` 语义。

## 10. 知识库管理页 `/kb`

静态页 `app/web/kb.html`（沿用聊天页的设计变量，英文 UI），接口挂在 `/api/kb/*`。五个区块：

1. **概览**：MySQL 块数、pending、done、Milvus 条数、关键条款数、「一致 / 不一致」标记。
2. **建库材料**：`data/kb/` 下每份文档的类型、字符数、行数、切出块数、关键条款数、是否有表格拆分；「看切块」展开逐块预览（dry-run，不写库、不碰 Milvus）；「重跑建库（切块 → pending）」按钮。
3. **手工录入**：选内容类型 → 粘贴 Markdown → 「切块预览」（标出关键条款、表格块、与库内重复的块）→「录入入库」（可勾「入库后顺手向量化」）。
4. **对话挖知识**：暂存表 extracted / kept / discarded 计数与批次数，已挖会话数 / 无可用知识会话数；「灌历史会话种子」「重跑挖掘」按钮；暂存表逐条查看。
5. **向量化与双写**：pending / done / Milvus 条数；「向量化待补块」按钮（支持填上限数量，用于演示中断）；「清库重建」（二次确认）。
6. **检索自测**：输入问题、Top-K → 显示命中块（标题、正文、章节路径、类型、id、相似度分数）。预置几个换说法的示例按钮（如 "postage"、"how much is shipping"）。

长任务（建库、挖掘、向量化）接口同步执行并返回结果摘要与日志尾部，页面显示「运行中」状态；数据量百级，同步可接受。同一时刻只允许一个长任务（进程内锁，冲突返回 409）。

## 11. 配置项（`Settings` 新增）

| 变量 | 默认 | 说明 |
|---|---|---|
| `MILVUS_URI` | `http://127.0.0.1:19531` | Milvus 地址（19530 被 mewhelp 占用，见 §12） |
| `MILVUS_COLLECTION` | `knowledge` | 集合名 |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-m3` | 模型 |
| `EMBEDDING_MODEL_DIR` | `F:/models/bge-m3` | 本地模型目录（不落 C 盘） |
| `EMBEDDING_DEVICE` | `cuda` | 设备 |
| `KB_DOCS_DIR` | `data/kb` | 文档目录 |
| `KB_CHUNK_MAX_CHARS` | 400 | 单块上限 |
| `KB_CHUNK_OVERLAP_CHARS` | 80 | 重叠上限 |
| `KB_TOP_K` | 5 | 在线检索条数 |
| `KB_MIN_SCORE` | 0.45 | 在线检索分数下限 |
| `KB_VECTORIZE_BATCH` | 32 | 向量化批大小 |
| `KB_MINE_BATCH_SIZE` | 10 | 每批会话数 |
| `KB_DEDUP_THRESHOLD` | 0.89 | 挖掘去重相似度阈值（Task 12 由 0.88 校准为 0.89） |

## 12. 部署

- `docker-compose.yml` 新增 `etcd`、`minio`、`milvus` 三个服务（版本与配置按 Milvus 官方 standalone compose，计划阶段 Context7 / 官方文件核对），`restart: unless-stopped`，数据卷用命名卷（落 `F:\DockerData`）。
- 端口：Milvus 19531→19530、健康检查 9092→9091。mewhelp 的 Milvus 占 19530 / 9091，且其 `restart=no`，两边可同时运行。minio 控制台不映射到宿主机。
- Makefile 新增：`kb-init-db`、`kb-preview`、`kb-build`、`kb-vectorize`、`kb-mine`、`kb-rebuild`、`kb-status`、`eval-kb`；`db-up` 改为同时等待 MySQL 与 Milvus 健康。
- 文档材料：`data/kb/returns-policy.md`、`product-faq.md`、`after-sales-manual.md`、`product-specs.md`，英文，围绕现有店铺设定（Acme Store）编写；其中至少一张超过 400 字符的表格（如各地区运费 / 时效表），至少一个超长政策段落，FAQ 含原 12 条。

## 13. 测试与验证

| 层 | 方式 |
|---|---|
| 切分器 | TDD 单测：标题路径、FAQ 多问法、短节整节一块、超长节一段一块且不合并、超长段落按句切、重叠裁到句号（无半截话）、表格按行切且每块带表头、表格不加重叠、关键条款识别 |
| 入库 / 向量化 / 去重 | TDD 单测（SQLite + FakeEmbedder + FakeVectorStore）：指纹去重、前后指针、pending → done、**中途抛异常后重跑补齐**、upsert 幂等、挖掘去重合并问法 |
| `query_faq` | 单测：出参结构不变、分数下限、只返回 done、空结果文案；原 `test_faq_postage_misses` 改为断言命中 |
| 管理接口 | FastAPI TestClient 单测（注入 fake） |
| 真实链路 | `mysql` / `milvus` / `gpu` marker 的集成测试：真 BGE-M3 + 真 Milvus 跑入库、中断、重跑、检索 |
| 检索质量（非代码产出，替代 TDD） | `evals/kb_retrieval_cases.jsonl`：约 20 条「换说法问题 → 期望命中的 section_path」，`make eval-kb` 报 Recall@5 与 MRR，用来校准 `KB_MIN_SCORE` |
| 挖掘 Prompt（非代码产出，替代 TDD） | `evals/kb_mining_cases.jsonl`：若干标注对话 → 期望抽出 / 不该抽出的问答，报准确与漏抽 |
| 去重阈值（数据类） | 在种子对话的重复组上跑，记录 kept / discarded 与预期是否一致，用来校准 `KB_DEDUP_THRESHOLD` |
| 回归 | ch02 `make eval-tool`（工具选择）与全部单测必须保持通过。（我的判断）`eval-tool` 只跑首调判工具选择、不执行工具，harness 注入 fake retriever 即可，不依赖 GPU / Milvus；`run_postage_probe.py` 会真实执行工具，改为接真 retriever，作为验收 1 的命令行证据 |

## 14. 交付物

- 演示命令：`make db-up`、`make kb-init-db`、`make kb-build`、`make kb-vectorize`、`make kb-mine`、`make dev` 后打开 `http://localhost:8000/kb` 与 `/`。
- 验收 2 演示：`make kb-rebuild` → `uv run python -m app.knowledge.cli vectorize --limit 10`（模拟中断）→ `/kb` 看到 pending > 0 → 点「向量化待补块」→ pending = 0 且两边条数一致。
- 测试结果、评估结果、`dev-notes/ch03.md`。

## 15. 方案取舍记录（Approaches）

| 方案 | 内容 | 取舍 | 结论 |
|---|---|---|---|
| 1 自写切分器 + FlagEmbedding 进程内 | 切分规则完全自控；模型在 API 进程 GPU 上 | 多写切分代码，但规则本就需自写；预览与入库同一函数 | **用户选定** |
| 2 LangChain 切分器 + 后处理 | `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter` | 库自带 overlap 按字符截会切出半截话、表格被当文本拆，后处理要推翻一半 | 否 |
| 3 独立嵌入服务 | 模型单独进程，HTTP 调用 | 多一套部署与健康检查，本章单进程不需要 | 否 |

其他已定决策：嵌入本机 GPU（用户选 A，否决云端 API）；暂存表加 `category` 列（用户选 A）；做 `/kb` 管理页（用户选 A）；挖掘 job 只提供命令（与参考教程一致）；文档英文（`query_faq` 契约为英文关键词）。

## 16. 留给实现者的决定（标注为我的判断，可在 review 中推翻）

- 关键条款词表的具体词条、种子对话的具体内容、四份文档的具体条款。
- HNSW 参数、FlagEmbedding 批大小、`max_length`。
- `/kb` 页的视觉细节（沿用聊天页设计变量即可）。
- `KB_MIN_SCORE` / `KB_DEDUP_THRESHOLD` 的最终值由评估集校准后写回默认值，并记入 dev-notes。

## 附录 A：ch03 DDL（用户原文 + `qa_extraction_staging.category` 一列 + 新表 `qa_mined_conversations`）

```sql
SET NAMES utf8mb4;

CREATE TABLE knowledge_chunks (
  id               BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'chunk 主键,与 Milvus 集合主键对齐',
  category         VARCHAR(255)    NOT NULL                COMMENT '分类 / 上级标题路径,进向量化文本',
  questions        TEXT            NOT NULL                COMMENT '问法或本节标题,多个问法换行分隔,进向量化文本',
  answer           TEXT            NOT NULL                COMMENT '正文答案,进向量化文本',
  section_path     VARCHAR(512)    NULL                    COMMENT '章节路径,元数据,溯源用,不进向量',
  content_type     VARCHAR(32)     NULL                    COMMENT '内容类型:faq / policy / manual 等,元数据',
  is_key_clause    TINYINT(1)      NOT NULL DEFAULT 0      COMMENT '是否关键条款,0 否 1 是,元数据',
  prev_chunk_id    BIGINT UNSIGNED NULL                    COMMENT '前一块指针,元数据',
  next_chunk_id    BIGINT UNSIGNED NULL                    COMMENT '后一块指针,元数据',
  vector_id        VARCHAR(64)     NULL                    COMMENT 'Milvus 集合 knowledge 里的主键,写入后回填',
  vectorize_status ENUM('pending','done') NOT NULL DEFAULT 'pending' COMMENT '待向量化 / 已向量化,双写幂等靠它',
  created_at       DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  updated_at       DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
  PRIMARY KEY (id),
  KEY idx_category (category),
  KEY idx_vectorize_status (vectorize_status),
  CONSTRAINT fk_chunks_prev FOREIGN KEY (prev_chunk_id) REFERENCES knowledge_chunks (id) ON DELETE SET NULL,
  CONSTRAINT fk_chunks_next FOREIGN KEY (next_chunk_id) REFERENCES knowledge_chunks (id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='知识库 chunk 原文权威源';

CREATE TABLE qa_extraction_staging (
  id               BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '暂存行主键',
  batch_no         VARCHAR(64)     NOT NULL                COMMENT '抽取批次号,一批几十个会话跑一次,分批防串味、按批追溯',
  source_ref       VARCHAR(255)    NULL                    COMMENT '来源会话 / 导出文件标识,溯源用,不入最终知识库',
  question         TEXT            NOT NULL                COMMENT 'LLM 从会话抽出的用户问法',
  answer           TEXT            NOT NULL                COMMENT 'LLM 从会话抽出的客服答案',
  category         VARCHAR(255)    NOT NULL                COMMENT 'LLM 从固定分类表中选出的分类,入库时写入 knowledge_chunks.category',
  status           ENUM('extracted','kept','discarded') NOT NULL DEFAULT 'extracted' COMMENT '已抽出待去重 / 去重保留 / 去重丢弃',
  created_at       DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '抽取写入时间',
  PRIMARY KEY (id),
  KEY idx_batch_no (batch_no),
  KEY idx_status (status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='历史对话抽 QA 的离线中转暂存表:分批抽取、整体去重,保留项入 knowledge_chunks,建库完成可清空';

-- 新增(用户选 A):记录已挖过的会话,抽出 0 条也记,防止重复送 LLM
CREATE TABLE qa_mined_conversations (
  conversation_id  BIGINT UNSIGNED NOT NULL                COMMENT '已挖掘的会话',
  batch_no         VARCHAR(64)     NOT NULL                COMMENT '所在抽取批次',
  pair_count       INT UNSIGNED    NOT NULL DEFAULT 0      COMMENT '抽出的问答对数,0 表示无可用知识',
  mined_at         DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '挖掘时间',
  PRIMARY KEY (conversation_id),
  KEY idx_batch_no (batch_no),
  CONSTRAINT fk_mined_conversation FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='对话挖掘进度:哪些会话已送过 LLM';
```
