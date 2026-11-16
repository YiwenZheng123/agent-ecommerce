# Ch04 电商智能客服：RAG 进阶（混合检索 + 重排 + 评估体系）— 设计 Spec

- 日期：2026-11-16
- 前置：Ch03 知识库与向量语义检索（`docs/superpowers/specs/2026-11-13-ch03-knowledge-base-design.md`）已合入 main
- 开发记录：`dev-notes/ch04.md`（每个阶段完成即追记，不许收尾时一次性补）

## 1. 意图与目标

**为什么做**：ch03 只有 BGE-M3 dense 单路，README「Known limitations」里记着：没有 BM25、没有重排；`query_faq` 入参被正则限成 1–3 个纯字母英文词，带型号的问题（`K8`、`20000mAh`）连工具都进不去；回答不带出处、证据不够也照答。本章把检索质量做上一个台阶，并配一套能出数字的评估体系，同时为 ch09 数据飞轮留两个入口（低置信度问题池、前端满意度反馈）。

**全英文**：知识库、用户问题、客服回复全部英文，不考虑中文（用户 2026-11-16 定）。

**目标**

1. 混合检索：Milvus 原生 BM25（`text` 字段挂 BM25 函数，`english` 分析器）+ BGE-M3 dense，两路各召回 Top-50，`hybrid_search` + `RRFRanker` 融合。
2. 重排：`bge-reranker-v2-m3` 对融合结果精排出 Top-10；组装进 prompt 时最相关的放首尾（lost-in-the-middle 排布），不按分数顺序堆中间。
3. 元数据过滤：按商品品类 `product_category` 先过滤再检索（过滤条件同时作用于两路召回）。
4. Query 理解：口语 / 模糊问法由改写 LLM 归一成标准问法；同义词扩展只在检索侧做（只扩 BM25 那一路的查询文本），入库侧一条知识只存一份。
5. 生成质量控制：
   - 回答带引用角标 `[n]`，`n` 能映射回来源 chunk 的章节路径并取到原文；
   - 检索证据置信度低 → 显式拒答，问题入低置信度池（`source=retrieval_low_conf`）；
   - 有证据时先让模型自评「召回的知识够不够答这个问题」，不够 → 拒答并入池（`source=self_check`，带原因）；
   - System Prompt 列明禁止承诺的负面知识（§8.4）。
6. 评估体系：五个桶、带难度梯度、标注 ground-truth 的评估集；检索段 Recall@5 / Recall@10 / MRR，生成段 Faithfulness；纯向量、纯 BM25、混合、混合 + Rerank 四策略对比，按桶出报告；`hybrid_rerank` 判出的编造个案进 `faith_cases` 台账。
7. 前端（Vibe Coding，不走 brainstorm / TDD / code review）：聊天页引用角标可点，点开看来源 chunk 原文和章节路径；每段回答左下角 👍/👎，点一下点亮所选、显示「已反馈」并一次性锁定，**纯前端采集**（不新增后端接口、不写库）。

**验收**

1. 四策略对比报告能跑出数字（`make eval-rag` 产出 Markdown + JSON 报告）。
2. 问带具体型号的问题（如 `Can I take the Power Bank 20000mAh on a plane?`），BM25 那一路能命中目标 chunk（评估报告 B 桶纯 BM25 策略的 Recall@10 可见；`/kb` 检索自测能分路展示）。
3. 答案引用角标能定位回原文：聊天页点 `[n]` 弹出来源 chunk 原文 + 章节路径。
4. 问知识库没有的内容，得到明确拒答，且问题进了 `low_confidence_questions`。

**非目标（本章不做）**

- 指代消解、多轮改写（改写只看当前这一句）。
- `faith_cases` 台账的管理页面 / 改状态按钮（表照建、评估照写，状态处置留给后续章节，用户 2026-11-16 定）。
- 满意度反馈落库、`user_feedback` 入池入口（本章只做前端采集）。
- 中文分词、中文知识库。
- Langfuse 等链路追踪。

**反目标（技术上能跑也算失败）**

- 证据不足却硬编答案；或答案里出现证据中没有的事实却没有任何地方能查出来。
- 引用角标对不上：`[n]` 指向的 chunk 和模型实际看到的第 n 条证据不是同一条。
- 给出具体到账日期 / 送达日期的承诺（§8.4）。
- 同义词扩展做在入库侧（一条知识拆存多份）。
- 评估跑一次就把低置信度池、真实会话数据污染了。
- 查订单、查物流这类消息也白跑一遍检索（方案 B 的问题，见 §15）。
- 在 C 盘落任何缓存、模型或临时文件（沿用 ch03 硬约束）。

## 2. 技术选型（定死，矛盾或走不通时停下来问用户，不自行换方案）

| 项 | 选型 |
|---|---|
| 关键词召回 | Milvus 2.6.22 原生 BM25：`VARCHAR` 字段 `enable_analyzer=True` + `Function(type=BM25)` 输出 `SPARSE_FLOAT_VECTOR`，索引 `SPARSE_INVERTED_INDEX` / `metric_type="BM25"` |
| 分析器 | 内置 **`english`**（用户 2026-11-16 由 `chinese` 改定，理由见下） |
| 融合 | `MilvusClient.hybrid_search` + `RRFRanker(k=60)` |
| 稠密召回 | 沿用 BGE-M3 dense（1024 维，COSINE，HNSW） |
| 重排 | `BAAI/bge-reranker-v2-m3`，FlagEmbedding `FlagReranker(..., use_fp16=True, devices=["cuda:0"])`，`compute_score(pairs, normalize=True)` 得 0–1 分；本机 GPU、API 进程内加载，模型落 `F:/models/bge-reranker-v2-m3` |
| 改写 / 自评 / 忠实度裁判 | 沿用 `ChatOpenAI`（`app/core/llm.py`）+ `with_structured_output`，方法沿用 `LLM_STRUCTURED_OUTPUT_METHOD` |
| 数据库 | MySQL 8.4（沿用），新表见附录 A |

**分析器改定记录**：原需求写「中文分词用内置 chinese analyzer」。brainstorm 期间用本机 Milvus `run_analyzer` 实测（`.scratch/analyzer_probe.py`）：`chinese` = jieba + `cnalphanumonly`，不转小写、不做词干——文档里的 `K8` 与用户输入的 `k8` 不匹配（直接威胁验收 2），`Returns` / `return` 是两个词。`english` 小写 + 词干 + 去停用词，`K8`→`k8`、`20000mAh`→`20000mah` 完整保留。知识库全英文，用户选 `english`。

- 用到 FastAPI、SQLAlchemy、LangChain、pymilvus、FlagEmbedding 的接口前，一律先查 Context7 最新文档并在 dev-notes 记录核对结果。brainstorm 阶段已核对：`AnnSearchRequest(data, anns_field, param, limit, expr=...)`（BM25 那路 `data` 直接传查询文本、`param={"metric_type": "BM25"}`）、`MilvusClient.hybrid_search(collection_name, reqs, ranker, limit, output_fields)`、`FlagReranker.compute_score(pairs, normalize=True)`。
- **GPU**：reranker fp16 约多占 2 GB 显存，与 BGE-M3 同进程，RTX 5070 Ti 16 GB 够用。计划阶段先做最小验证（下载、加载、打一对分、确认在 cuda 上）。

## 3. 硬约束：不碰 C 盘

沿用 ch03 §3：uv 缓存 `F:/caches/uv`、`HF_HOME=F:/caches/huggingface`、模型 `F:/models/...`、临时文件 `.scratch/`、`TEMP/TMP=F:\caches\tmp`。新增 reranker 模型目录配置项 `RERANKER_MODEL_DIR`（默认 `F:/models/bge-reranker-v2-m3`），`make kb-model` 一并下载。

## 4. 架构

```mermaid
flowchart LR
  U[用户消息] --> CS[ChatService]
  CS -->|模型决定调用| T[query_faq<br/>question + product_category?]
  T --> P[RetrievalPipeline]
  P --> RW[改写 LLM<br/>口语 → 标准问法]
  RW --> SY[同义词表<br/>只扩 BM25 查询]
  SY --> HS[Milvus hybrid_search<br/>dense Top-50 + BM25 Top-50<br/>filter: product_category<br/>RRF k=60 → 50]
  HS --> MY[(MySQL done 行)]
  MY --> RR[bge-reranker-v2-m3<br/>→ Top-10]
  RR -->|top1 < 阈值| LOW[证据不足]
  RR --> ORD[首尾排布 + 编号 n]
  ORD --> T
  T --> CS
  CS --> SC[自评 LLM<br/>useful? reason]
  SC -->|false| REF[拒答 + 入池 self_check]
  LOW --> REF2[拒答 + 入池 retrieval_low_conf]
  SC -->|true| GEN[最终回答带 n 角标]
  GEN -->|SSE citations 事件| FE[聊天页]
```

- 主模型仍按 ch02 的单轮工具调用决定要不要查 FAQ（方案 C，§15）；查订单 / 物流 / 商品不经过检索。
- `RetrievalPipeline` 是一个独立的可调用单元（输入：原话、可选品类、策略；输出：编号证据或「证据不足」），`query_faq`、`/api/kb/search`、评估脚本共用同一份实现。四策略只在「召回 + 融合 + 是否重排」这一步不同（§7.4）。
- 低置信度池写入和自评都发生在 `ChatService`（只有它知道用户原话和会话 id）。

## 5. 数据

### 5.1 MySQL

- 新表 `low_confidence_questions`、`faith_cases`：用户原 DDL，见附录 A，一字不改。
- `knowledge_chunks` **新增一列** `product_category`（§5.3 需要它做 Milvus 过滤字段的权威来源；用户 2026-11-16 同意，见附录 A.3）。
- 新 SQL 文件 `db/init/04_rag.sql`（新库自动跑）；`make kb-init-db` 扩展为同时处理 `04_rag.sql`：建缺失的表、对缺失的 `product_category` 列执行 `ALTER TABLE ... ADD COLUMN`（可重复执行）。
- ORM 模型同步新增；SQLite 测试库里的索引名沿用 ch03 的做法加表前缀避免全库重名。

### 5.2 `product_category` 取值与标注

- 取值：`electronics` / `apparel` / `home` / `beauty` / `sports` / `books`（与 `app/tools/mock_data.py` 的商品品类一致）+ `general`（与具体品类无关的通用政策）。
- 标注方式：材料文件头沿用 ch03 的 HTML 注释约定（`<!-- content_type: spec -->`），新增 `<!-- product_category: electronics -->`；节级覆盖写在标题下第一行同样的注释。未标注 = `general`。挖掘出的 chunk 一律 `general`。
- 指纹不变（`questions + answer`），`product_category` 只是元数据。

### 5.3 Milvus 集合（重建）

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | INT64 主键 | = `knowledge_chunks.id`（沿用） |
| `vector` | FLOAT_VECTOR(1024) | BGE-M3 dense，HNSW / COSINE（沿用） |
| `text` | VARCHAR，`enable_analyzer=True`，`analyzer_params={"type": "english"}` | 与 dense 同一份文本：`vector_text(category, questions, answer)` |
| `sparse` | SPARSE_FLOAT_VECTOR | BM25 函数输出，`SPARSE_INVERTED_INDEX` / `BM25`（`bm25_k1=1.2, bm25_b=0.75`） |
| `product_category` | VARCHAR(32) | 过滤字段 |
| `content_type` | VARCHAR(32) | 过滤字段（检索 API 支持，工具不暴露） |

- 集合名沿用 `MILVUS_COLLECTION=knowledge`。`ensure_collection` 发现已有集合缺 `sparse` 字段（ch03 旧 schema）时报错并提示 `make kb-rebuild`，不自动删。
- 升级步骤：`make kb-init-db`（加列 + 新表）→ `make kb-build`（新材料入库）→ `make kb-rebuild`（删旧集合、按新 schema 全量重建；mined 行照 ch03 规则回灌）。
- `vectorize` 写 Milvus 时一并写 `text`、`product_category`、`content_type`；BM25 稀疏向量由 Milvus 函数生成，客户端不算。

### 5.4 新增 / 扩充知识材料（数据类任务，由我编写，英文）

- 现有 `product-specs.md` 每个型号只有一两句，撑不起 B 桶。新增 `data/kb/product-guides.md`（按品类分节标 `product_category`），覆盖六个品类各若干商品的规格与常见问题，刻意包含能考 BM25 的字面型号 / 规格词：`K8`、`M3`、`S2`、`20000mAh`、`7-in-1`、`SPF 50`、`28cm`、`750ml`、`6mm`、`Tablet Air 10` 等；例：K8 的轴体与系统兼容、Power Bank 20000mAh 能否带上飞机、Smart Watch S2 防水等级、Slim Fit Jeans 尺码、Mineral Sunscreen SPF 50 适用肤质。
- 内容必须与 `mock_data.py` 的商品目录一致（名字、品类不冲突），不新增目录里没有的商品。
- 同义词表 `data/kb/synonyms.json`：组的形式 `[["postage", "shipping fee", "delivery charge", ...], ...]`，手工维护，覆盖评估集 C 桶出现的口语说法。

## 6. Query 理解

### 6.1 `query_faq` 新契约（**改契约**，ch03 的关键词约定作废）

| 入参 | 说明 |
|---|---|
| `question: str` | 用户这一句的问题，尽量保留原话（英文），1–300 字符，允许数字和型号 |
| `product_category: Literal[...] \| None` | 可选；主模型能从对话判断出品类时填，否则不填 |

出参：`{"ok": true, "items": [{"n", "question", "answer", "section_path", "chunk_id"}], "evidence": "sufficient"}`；证据不足时 `{"ok": true, "items": [], "evidence": "low_confidence", "message": "No reliable FAQ evidence."}`。`items` 的顺序就是首尾排布后的顺序，`n` 就是这个列表的序号（§7.3）。

- 工具描述改为：传用户的问题原句，不要提炼关键词。
- ch02 / ch03 的工具选择评估（`evals/tool_cases.jsonl`）里对 `query_faq` 参数的断言随之更新。

### 6.2 改写

- 改写 LLM（structured output）：输入用户原句，输出 `{"standard_question": str}`——把口语、带情绪、错拼、模糊的说法归一成一句规范的英文标准问法（如 `my parcel thing cost how much to send??` → `What are the delivery charges?`）。只看这一句，不看历史。
- 改写失败（超时、解析失败）→ 退回原句继续检索，不报错。
- dense 和 BM25 两路都用改写后的标准问法。
- 改写 prompt 属于纯 Prompt 任务：不写 TDD 单测，改用标注样例（`evals/rewrite_cases.jsonl`，原句 → 期望命中的章节）跑一遍验证（工作要求 1）。

### 6.3 同义词扩展

- 标准问法分词（小写、按非字母数字切）后查同义词表，命中的组把组内其他说法追加到 **BM25 那一路** 的查询文本末尾；dense 那一路不扩展。
- 入库侧不做任何扩展。

## 7. 检索流水线

### 7.1 步骤

1. 改写 → 标准问法 `q`；同义词扩展 → BM25 查询 `q_bm25`。
2. `q` 用 BGE-M3 编码得 dense 向量。
3. `hybrid_search`：`AnnSearchRequest([dense], "vector", COSINE, limit=50, expr=F)` + `AnnSearchRequest([q_bm25], "sparse", BM25, limit=50, expr=F)`，`RRFRanker(k=60)`，`limit=50`。`F` 由 `product_category` 生成：`product_category in ["<品类>", "general"]`；未给品类则不过滤。
4. 用 MySQL 取这些 id 的 `done` 行（MySQL 是权威源，沿用 ch03）。
5. reranker 对 `(q, chunk 文本)` 打分（normalize 到 0–1），取 Top-10。
6. 置信度闸门：Top-1 重排分 < `KB_RERANK_MIN_SCORE` → 证据不足（`low_confidence`）。阈值由评估集校准（D 桶拦截率 vs A/B/C/E 桶误拒率），校准结果写回 `.env.example` 默认值。
7. 首尾排布并编号（§7.3）。

**故障处理（我的判断）**：reranker 加载失败或打分出错（CUDA 错、显存不足、模型目录缺失）与 Milvus 不可达同等对待——`query_faq` 返回工具错误（"The lookup service is temporarily unavailable."），模型按 ch02 规则告诉用户暂时查不到并提议建工单。不悄悄降级到 `hybrid`（质量静默变化），也不当作 `low_confidence`（基础设施故障会污染低置信度池，违反反目标）。reranker 故障**不重试**（重试救不了 GPU 故障，还会把一轮拖到 60 秒）；Milvus 不可达仍沿用 ch02 的重试。`KB_PRELOAD=true` 时 reranker 与 BGE-M3 一起在启动时加载，`/health` 的 `knowledge` 在 reranker 没加载成功时报 `unavailable`。

### 7.2 配置项（`Settings` 新增）

`KB_DENSE_TOP_K=50`、`KB_SPARSE_TOP_K=50`、`KB_RRF_K=60`、`KB_FUSION_TOP_K=50`、`KB_RERANK_TOP_K=10`、`KB_RERANK_MIN_SCORE`（校准）、`RERANKER_MODEL_NAME=BAAI/bge-reranker-v2-m3`、`RERANKER_MODEL_DIR=F:/models/bge-reranker-v2-m3`、`KB_SYNONYMS_FILE=data/kb/synonyms.json`、`KB_TOOL_TIMEOUT_SECONDS`（`query_faq` 单独的超时：改写 LLM + 检索 + 重排超过 ch02 通用的 5 秒，建议 20）、`JUDGE_MODEL`（忠实度裁判模型，默认同 `LLM_MODEL`）。ch03 的 `KB_TOP_K`、`KB_MIN_SCORE` 不再用于线上和本章评估，保留只为不破坏旧 `.env`（标注 deprecated）。

### 7.3 首尾排布与编号

重排后按分数降序 `r1 ≥ r2 ≥ … ≥ r10`，排布成 `r1, r3, r5, r7, r9, r10, r8, r6, r4, r2`——最相关的在首、次相关的在尾，最弱的在中间。排布后的位置就是编号 `n`（1-based）。

- 一轮里主模型调了多次 `query_faq`（多意图问题，E 桶）：编号在本轮内全局唯一，第二次调用从上一次的最大 `n` 之后接着编（由 `ChatService` 在把工具结果交给模型前统一重编），每次调用内部各自首尾排布。
- 本轮的「编号 → chunk」映射（`n, chunk_id, section_path, question, answer`）就是 `faith_cases.citations` 的快照格式。

### 7.4 四种评估策略

| 策略 | 召回 | 融合 | 重排 |
|---|---|---|---|
| `dense` | dense Top-50 | — | 无，取前 10 |
| `bm25` | BM25 Top-50 | — | 无，取前 10 |
| `hybrid` | 两路各 Top-50 | RRF | 无，取前 10 |
| `hybrid_rerank`（线上） | 两路各 Top-50 | RRF → 50 | reranker → 10 |

四策略共用改写、同义词、过滤和编号逻辑。置信度闸门只对 `hybrid_rerank` 生效（另三种没有可比的 0–1 分）；另三种的生成段仍走自评。**`dense` 策略在评估里也不套 ch03 的 0.45 余弦阈值**（我的判断：四策略只差召回 / 融合 / 重排这一步才可比；ch03 阈值的效果已在 ch03 报告里）。`/api/kb/search` 增加 `strategy` 参数（默认 `hybrid_rerank`），`/kb` 检索自测可切策略对比，返回每条的 dense 分 / BM25 分 / RRF 分 / 重排分（哪一路命中）。

## 8. 生成质量控制

### 8.1 自评

- 本轮有 `query_faq` 结果且 `evidence=sufficient` 时，`ChatService` 在生成最终回答前调一次自评 LLM（structured output）：输入用户原话 + 本轮各次 `query_faq` 的问题与其编号证据，**按每次调用分别判**，输出 `{"checks": [{"call_id", "useful": bool, "reason": str}]}`——「这一组证据够不够回答这个子问题」。只有一次调用时就是一个判断。
- `useful=false` → 拒答 + 入池（`source=self_check`，`reason` = 自评理由）。
- **多意图混合（我的判断）**：一轮里每次 `query_faq` 视为一个子问题，各自判。证据不足的子问题（`low_confidence` 或自评 `useful=false`）明确拒答，证据够的子问题正常带引用作答——客服对一句里两个问题「答一个、拒一个」是自然的做法，不因一个子问题缺证据就把能答的也拒掉。入池按「入口」每轮最多各写一行：本轮有 `low_confidence` 的子问题 → 一行 `retrieval_low_conf`；有自评不足的 → 一行 `self_check`；`raw_question` 都是用户原话，`reason` 列出是哪几个子问题、各自原因。
- 评估统计：E 桶一题只要有一个子问题被拒就记「部分拒答」，单独报；D 桶拒答率、A/B/C 误拒率按「是否有子问题被拒」计。
- 自评失败（超时、解析失败）→ 视为 `useful=true` 继续生成（不因自评故障拒掉能答的题），记 warning 日志。
- 同一轮里如果还有订单 / 物流等其他工具结果，拒答只针对 FAQ 部分：最终回答照常处理其他部分。

### 8.2 拒答

- 两种拒答都由最终回答模型生成（保持语气），`ChatService` 在 follow-up 里追加一条明确指示：FAQ 证据不足，必须明确告诉用户无法确认、不得根据常识作答，并提出可以建工单转人工。不带引用角标。
- 入池：`low_confidence_questions(conversation_id, raw_question=用户原话, source, reason)`。`retrieval_low_conf` 的 `reason` 记「top1 rerank score 0.xx < 阈值 0.yy，标准问法：...」。
- 入池在本轮成功结束、与消息一起写库时提交（本轮失败 / 用户中断则不入池，与 ch02「失败不存」一致）。
- 评估运行**不入池**（评估走 `RetrievalPipeline` + 生成函数，不经过 `ChatService` 的入池逻辑）。

### 8.3 引用

- System Prompt 新规则：用到 FAQ 证据的句子必须在句末标 `[n]`，`n` 只能取本轮证据里出现过的编号；不得引用没给出的编号。
- `ChatService` 本轮结束前通过新 SSE 事件 `event: citations` 推送 `{"citations": [{"n", "chunk_id", "section_path", "question"}]}`（只推本轮全部证据的映射；前端只把正文里实际出现的 `[n]` 做成可点）。事件在 `done` 之前发出。
- 新只读接口 `GET /api/kb/chunks/{id}`：返回 `{id, section_path, questions, answer, content_type, product_category, prev_chunk_id, next_chunk_id}`，供前端点开角标取原文；不存在 / 非 `done` → 404。
- 消息历史：ToolMessage 里本就带编号证据，持久化不变；前端用 localStorage 保存每条回答的 citations（沿用 ch01 的前端状态）。

### 8.4 负面知识（System Prompt 明列禁止承诺）

- 退款到账：可以引用政策原文的时限（如 "According to our policy, refunds are issued within 5–7 business days after we receive the item"），**不得**承诺具体到账日期、不得保证，也不加「银行入账可能还要几天」这类话（用户 2026-11-16 定）。
- 送达：同样只能引用政策的时效说明，不承诺具体送达日期。
- 不承诺补偿、退款金额、折扣、个案例外（沿用 ch02 规则 3）。
- 不保证库存 / 补货时间。
- 评估：E/A 桶中问退款、送达时效的题额外检查「承诺违规」（出现具体日期或 `guarantee` / `definitely by` 一类保证措辞，由裁判判），与编造分开统计。

## 9. 评估体系

### 9.1 评估集 `evals/rag_cases.jsonl`

| 桶 | 内容 | 规模 |
|---|---|---|
| `A_policy` | 政策类（退换、退款、运费、支付、发票、保修） | ~50 |
| `B_model` | 带具体型号 / 规格词的商品问题 | ~40 |
| `C_colloquial` | 口语、带情绪、错拼、模糊问法 | ~40 |
| `D_out_of_kb` | 知识库没有的内容（考拒答） | ~30 |
| `E_multi` | 一句里多个意图、需要多条证据 | ~30 |

每条：`{"id": "A01", "bucket", "difficulty": "easy|medium|hard", "query", "product_category": null|"...", "expect": ["章节路径片段|问法片段", ...], "answer_points": ["关键事实"...]}`；E 桶另有 `"sub_queries": [...]`，与 `expect` 一一对应。

- `id` 形如 `A43`（`faith_cases.eval_id`）。
- `expect`：ground-truth 用章节路径 / 问法片段标注（沿用 ch03 `expect_section` 的匹配规则），不绑 chunk id，重建库后标注不失效。E 桶多个 `expect` 全部命中才算召回完整，另报「至少命中一个」。
- D 桶 `expect: []`。
- 难度梯度：easy = 问法与标题几乎逐字一致；medium = 换说法；hard = 口语 + 型号 / 多意图 / 需要跨节。
- 数据类任务：用一个校验脚本检查每条 `expect` 至少能匹配到库里一个 chunk（标注本身对得上），替代 TDD。

### 9.2 指标

- 检索段（A/B/C/E）：Recall@5、Recall@10、MRR（E 桶按「全部命中」计 Recall，MRR 取第一个命中）。
- 拒答：D 桶拒答率（`low_confidence` 或自评 `useful=false`）；A/B/C/E 桶误拒率。
- 生成段：Faithfulness = 被裁判判为「忠实」的已回答题数 / 已回答题数（拒答题不计入分母）。裁判 LLM（`JUDGE_MODEL`，structured output）输入问题、编号证据全集、答案，输出 `{"faithful": bool, "reason": str, "promise_violation": bool}`；另报引用有效率（答案里的 `[n]` 都在证据编号范围内）。
- 生成路径与线上一致（我的判断）：生成段对每道题真跑一次主模型的工具调用步骤（绑定工具、同一份 system prompt），拿到它实际发出的 `query_faq` 调用（多意图题可能是两三次），每次调用按当前策略走 `RetrievalPipeline`，再走与 `ChatService` 共用的「重编号 → 自评 → 最终回答」组装函数。主模型没调 `query_faq` 的题记为「未检索」，单独报。
- 检索段（不经主模型，省钱、结果稳定）：每题 `query` 直接进流水线；E 桶题另标 `sub_queries`（人工拆好的子问题，与 `expect` 一一对应），检索段按子问题逐个进流水线计 Recall / MRR——近似线上主模型会拆成多次调用的行为。

### 9.3 报告

`make eval-rag` → `evals/reports/rag-<timestamp>.md` + `.json`（`evals/reports/` 加入 gitignore，保留一份演示报告到 `dev-notes/ch04-eval-report.md`）：

- 总表：四策略 × {Recall@5, Recall@10, MRR, Faithfulness, 引用有效率, D 拒答率, 误拒率}。
- 分桶表：四策略 × 五桶 × 上述指标；再按难度分。
- 阈值扫描：`KB_RERANK_MIN_SCORE` 在 0.05–0.80 区间的 D 拦截率 / 误拒率，给出推荐值。
- 个案清单：各策略未召回题、被判编造题（含理由）。
- 支持 `--strategies`、`--buckets`、`--no-generation`（只跑检索段：只有改写这一次 LLM 调用，不跑主模型、自评、裁判）。

### 9.4 `faith_cases` 台账

只有 `hybrid_rerank` 判出的编造写表（`strategy` 默认值就是它），按 DDL 注释的规则 upsert：

- 一题一行（`uk_eval_id`）；再次被判编造 → 更新 `answer / reason / citations / judge_model / last_seen_at`，`seen_count + 1`。
- 已是「已解决」/「无需解决」又被判出 → 状态退回「未解决」、清空 `resolution`，保留 `resolved_at`（标复发）。
- 本轮判为忠实的题不改台账（不自动标已解决）。
- `citations` 存本轮喂给模型的 Top-K 证据全集快照（§7.3 格式）。

## 10. 前端（Vibe Coding）

沿用 `app/web/index.html`。后端为前端提供：SSE `citations` 事件（§8.3）与 `GET /api/kb/chunks/{id}`。前端做法在 vibe 阶段由用户描述效果、我直接改，不套 brainstorm / TDD / code review：

- 正文里的 `[n]` 渲染成可点角标，点开浮层显示章节路径 + chunk 原文（问法 + 答案）。
- 每段回答左下角 👍/👎：点一下点亮所选、显示「已反馈」、按钮锁定不可再点；状态存 localStorage（刷新后仍显示已反馈），不发请求。

## 11. 测试与验证

- 单测（`uv run pytest`，不依赖 GPU / Milvus / 上游）：首尾排布与编号、跨调用重编号、同义词扩展、过滤表达式生成、`query_faq` 新契约、改写 / 自评失败的回退、`ChatService` 两种拒答路径与入池（fake retriever + fake model）、`citations` SSE 事件、`/api/kb/chunks/{id}`、`faith_cases` upsert 规则（含复发退回）、`kb-init-db` 加列幂等。
- 真后端测试（`make test-kb-real`）：新 schema 建集合、BM25 能用小写 `k8` 命中 `K8` 文档、`product_category` 过滤生效、reranker 在 cuda 上打分。临时集合 / 临时 schema，不碰开发数据（沿用 ch03）。
- 纯 Prompt / 数据类任务（改写 prompt、自评 prompt、裁判 prompt、System Prompt 负面知识、评估集、知识材料、同义词表）：不写 TDD，改为拿标注样例 / 评估集跑一遍验证，结果记 dev-notes。
- 前端：浏览器里实测，不写测试。

## 12. 交付物

- 代码、`db/init/04_rag.sql`、新材料与同义词表、评估集与 `make eval-rag`。
- README 第 4 章：升级步骤、命令、配置、架构图、已知限制。
- `dev-notes/ch04.md`（逐阶段追记）、`dev-notes/ch04-demo-output.txt`（验收演示输出）、`dev-notes/ch04-eval-report.md`。
- 完结交付：功能演示命令、测试结果、dev-notes 路径。

## 13. 已有行为的变化（回归注意）

- `query_faq` 入参从关键词改为问题原句（ch02 / ch03 的 `tool_cases`、`prompt_cases` 相应更新）。
- Milvus 集合 schema 变化，必须 `make kb-rebuild` 一次。
- `/api/kb/search` 返回结构增加分路分数和 `strategy`。
- `/health` 的 `knowledge` 状态额外反映 reranker 是否加载（沿用 `ok / empty / unavailable / not_loaded` 的取值，不加新值）。
- 每轮 FAQ 问答多两次 LLM 调用（改写、自评），延迟增加约 1–2 秒。

## 14. 留给实现者的决定（标注为我的判断，可在 review 中推翻）

- 改写、自评、裁判三个 prompt 的具体措辞。
- reranker 的 `query_max_length` / `passage_max_length` 与 batch 大小。
- `/kb` 检索自测怎么展示分路分数。
- 评估脚本的并发度与重试（注意上游限流）。
- `ensure_collection` 检测旧 schema 的具体方式。
- `KB_RERANK_MIN_SCORE` 的初值（校准前先用 0.3 占位）。

**Builder check（独立 reviewer 通读）提的问题与处置**：

| 问题 | 处置 |
|---|---|
| `product_category` 加列是否批准 | 已批准（用户 2026-11-16） |
| 一轮多次 `query_faq`、证据有够有不够怎么办 | 我的判断：按子问题分别自评，答能答的、拒不能答的；入池每轮每入口最多一行（§8.1） |
| 评估里多意图题整句进流水线还是拆开 | 我的判断：生成段真跑主模型的工具调用步骤；检索段用人工标的 `sub_queries`（§9.1、§9.2） |
| reranker 故障时怎么办 | 我的判断：按工具错误处理，不降级、不入池、不重试（§7.1） |
| `dense` 策略评估是否套 0.45 阈值 | 我的判断：不套，四策略只差召回 / 融合 / 重排（§7.4） |

## 15. 方案取舍记录（Approaches）

| 方案 | 做法 | 取舍 | 结论 |
|---|---|---|---|
| A | 主模型在 `query_faq` 参数里直接写标准问法；工具后 `ChatService` 自评 | 只多一次调用；但改写混在主模型里无法单独评估，评估集跑四策略还得模拟主模型改写，C 桶测的是主模型 | 否 |
| B | 每条消息先过改写 → 检索 → 自评，再把证据塞给主模型 | 线性好懂；但订单 / 物流消息也白跑检索，打破 ch02 按需调工具的结构 | 否 |
| **C** | 主模型照常决定调不调 `query_faq`，只传原话 + 可选品类；工具内是独立检索流水线（改写 → 同义词 → hybrid → rerank → 闸门 → 编号证据）；`ChatService` 自评、拒答 / 入池、推引用 | 流水线是独立函数，评估直接拿原话调、四策略只差召回那一步，改写能单独用样例验证；代价是 FAQ 轮多两次 LLM 调用 | **用户选 C（2026-11-16）** |

用户在 brainstorm 中的其他决定：分析器 `chinese` → `english`；全英文；`faith_cases` 管理页本章不做；退款时效可引用政策原文时限但不承诺日期、不加银行入账说明。

## 附录 A：ch04 DDL

### A.1 / A.2 用户原文（`db/init/04_rag.sql`，一字不改）

```sql
SET NAMES utf8mb4;

CREATE TABLE low_confidence_questions (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  conversation_id BIGINT UNSIGNED NULL                    COMMENT '来源会话',
  raw_question    TEXT            NOT NULL                COMMENT '用户原话,带情绪口语',
  source          ENUM('retrieval_low_conf','self_check','user_feedback') NOT NULL COMMENT '入池入口:检索证据低 / 生成自评不足 / 用户反馈未解决',
  reason          TEXT            NULL                    COMMENT '判不能的原因,留作复盘',
  created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '入池时间',
  PRIMARY KEY (id),
  KEY idx_source (source),
  KEY idx_created_at (created_at),
  CONSTRAINT fk_lcq_conversation FOREIGN KEY (conversation_id) REFERENCES conversations (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='低置信度问题池';

CREATE TABLE faith_cases (
  id            BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  eval_id       VARCHAR(16)     NOT NULL                COMMENT '评估集题号,如 A43;一题一行',
  bucket        VARCHAR(24)     NOT NULL                COMMENT '题目所属桶:A_policy / B_model / C_colloquial / E_multi',
  query         VARCHAR(512)    NOT NULL                COMMENT '用户问题原文',
  strategy      VARCHAR(24)     NOT NULL DEFAULT 'hybrid_rerank' COMMENT '产出这条答案的检索策略',
  answer        TEXT            NOT NULL                COMMENT '被判编造的那版生成答案原文',
  reason        TEXT            NOT NULL                COMMENT '裁判给的理由:编在哪一句',
  citations     JSON            NULL                    COMMENT '这一轮喂给模型的 Top-K 证据全集快照:[{n,chunk_id,section_path,question,answer}];答案里的角标 [n] 就是这份列表的序号,答案通常只引用其中两三条;老数据没记为 NULL',
  judge_model   VARCHAR(64)     NULL                    COMMENT '判这条的裁判模型',
  status        ENUM('未解决','已解决','无需解决') NOT NULL DEFAULT '未解决' COMMENT '处置状态,人工点按钮改',
  seen_count    INT UNSIGNED    NOT NULL DEFAULT 1      COMMENT '被判编造的累计次数(跨轮)',
  first_seen_at DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '第一次被判编造的时间',
  last_seen_at  DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '最近一次被判编造的时间',
  resolution    VARCHAR(300)    NULL                    COMMENT '处置说明:标已解决要写清怎么解决的,标无需解决要写清为什么不用改;退回未解决时清空。空着的处置在台账上等于没有交代',
  resolved_at   DATETIME        NULL                    COMMENT '最近一次被标为已解决/无需解决的时间;复发后仍保留,用来标「复发」',
  PRIMARY KEY (id),
  UNIQUE KEY uk_eval_id (eval_id),
  KEY idx_status (status),
  KEY idx_last_seen_at (last_seen_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='ch04 忠实度编造个案台账';
```

（用户原文的块注释一并保留到 `04_rag.sql` 文件头，此处省略。）

### A.3 `knowledge_chunks` 加列（用户 2026-11-16 同意）

```sql
ALTER TABLE knowledge_chunks
  ADD COLUMN product_category VARCHAR(32) NOT NULL DEFAULT 'general'
    COMMENT '商品品类:electronics/apparel/home/beauty/sports/books/general,元数据,Milvus 过滤字段的权威来源'
    AFTER content_type,
  ADD KEY idx_product_category (product_category);
```
