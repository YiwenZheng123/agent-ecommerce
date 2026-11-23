# ch09 可观测性与数据飞轮 设计

日期：2026-11-23　分支：`feat/ch09-observability-flywheel`　来源：用户 ch09 需求 + 用户给定建表 DDL

## 意图

给客服系统装上「眼睛」，再把答不上的问题变成改进燃料：

- **看得见**：每条请求在自部署的 Langfuse 里铺开完整 trace 树（每个节点的 prompt、工具调用、检索结果、token、耗时），并按意图统计 token 花销，知道钱花在哪类问题上。
- **转得动**：三个入口（检索证据置信度低 / 生成前模型自评不够答 / 用户 👎）把问题送进 ch04 的 `low_confidence_questions` 池，后台立刻标准化 → 查重 → 进待审队列，人工审核通过后走 ch03 落库流程写回知识库；同一个问题再问就能答对，飞轮转完一整圈。
- **量得准**：复用 ch04 评估集和指标，每次改动后跑一轮，分数落 `eval_runs`，按时间连成趋势，哪个指标在下滑一眼看出。

## 目标 / 非目标 / 反目标

- 目标：验收标准 1–6（见文末）全部可演示；三个入口落池时都带当轮召回快照，审核人能判断「知识库真缺」还是「有但没检到」。
- 非目标：低置信度问题按主题归类的微调分类器（下一步）；定时评估（用户改为「改动后跑」）；Langfuse 的 Prompt 管理、数据集、在线评估功能。
- 反目标：
  - 链路数据出自家服务器（Langfuse 必须自部署，不用云端）。
  - 飞轮处理拖慢用户这一轮回复（标准化、查重一律在后台）。
  - Langfuse 不可用时聊天跟着挂（可观测性是旁路，失败只打日志）。
  - 阈值拍脑袋定（`evidence_confidence` 阈值必须拿 ch04 评估集校准）。
  - 审核通过的内容绕过 ch03 落库流程直接写库。

## 约束

- 技术选型定死：Langfuse 开源自部署；FastAPI / SQLAlchemy / LangChain / LangGraph / Milvus 沿用。实现中发现矛盾或走不通，停下来问用户，不自行换方案。
- 涉及库 / 框架 / API 的用法一律先查 Context7 最新官方文档。已查到的要点：Langfuse 服务端当前为 v4 镜像（`docker.langfuse.com/langfuse/langfuse:4` + worker），依赖 Postgres、ClickHouse、Redis、S3 兼容存储；Python SDK v4 基于 OpenTelemetry，LangChain 集成用 `langfuse.langchain.CallbackHandler`，trace 级属性（tags / metadata / session_id / user_id）改用 `propagate_attributes()` 上下文管理器，**只作用于其作用域内此后创建的 observation，不回填**；聚合查询用 Metrics API v2（`GET /api/public/v2/metrics`）和 Observations API v2。
- 建表 DDL 以用户在对话中给定的版本为准（原文见附录 A），原样落 `db/init/08_ch09_flywheel.sql`，不改表结构。
- 流程：Superpowers 全程；纯 Prompt / 数据类任务用标注样例或评估集验证代替 TDD；前端用 Vibe Coding，不走 brainstorm / TDD / code review。
- 过程留痕：`dev-notes/ch09.md` 每个阶段完成即追记（关键原话、产出路径与评审结论、拒绝 / 纠偏、翻车与返工）。
- 缓存、模型、数据目录继续放 F: 盘。

## 方案（已与用户确定）

### 飞轮流水线什么时候跑（用户选 A）

- **A. 落池后后台立即跑（选中）**：`log_turn` 写完历史和池子行之后起后台任务做标准化 → 查重 → 入队；另配一条批处理命令补跑 `matched_review_id IS NULL` 的行（失败 / 超时 / 进程重启遗留）。演示时几秒内待审页可见，不拖慢回复。
- B. 只做批处理：最简单，但验收 2、4 要多跑一步，不像飞轮。
- C. 请求内同步跑：拖慢兜底回复，不可取。

### 模型自评接在哪（用户选「agent 子图里」）

先前给出的「A：每次 query_faq 后自评 / B：闸后加节点」两选项有误：ch05 起 Agent 只绑定 `query_order / query_logistics / query_product`（`app/graph/agent.py:30`），没有 query_faq；知识证据全部来自主图 `retrieve` / `retrieve_multi`，经置信度闸放行后作为材料进 Agent。更正后用户确认的落点：**agent 子图入口新增 `self_check` 节点，在第一次 `agent_llm` 之前，只在本轮带证据时跑**（知识类、退款路径）；业务类 / 闲聊跳过。主图结构与闸的位置不动。

### 评估什么时候跑（用户改为「每次改动后跑」，两种改动都算）

- 知识库改动（审核通过写库）后：自动跑一轮**只算检索段**（Recall@K、MRR，只用本地向量 + 精排模型，零 API 费用）。
- 代码 / Prompt / 配置改动后：手动跑**全量**（含 Faithfulness，花裁判调用）。
- 两者都记 `triggered_by='手动'`；DDL 里的 `'定时'` 保留不用。趋势上检索段轮次的 Faithfulness 显示为空，不当 0。

### 其余 how（我的决定，已向用户声明）

- Langfuse 用当前 v4 自部署栈；查重先用 BGE-M3 在队列全部行里取 Top-5 相近候选，再由模型一次调用同时完成标准化与同义判断（对照课程后用户确认：候选含已审行，命中「通过」行做复发回退）；按意图 token 统计 = 意图写进 trace + 脚本走 Langfuse API 汇总。

## 设计

### 1. Langfuse 接入

**部署**（`docker-compose.langfuse.yml`，与现有 compose 分文件，`make lf-up` / `lf-down`）：langfuse-web、langfuse-worker、postgres、clickhouse、redis、minio（Langfuse 自用一份，不与 Milvus 的 MinIO 混用，避免 bucket / 凭据耦合）。宿主端口避开现有占用（3307、19531、9092）：web `3100`，其余只绑 127.0.0.1 且不与 Milvus 冲突。用 `LANGFUSE_INIT_*` 环境变量预建组织、项目和一对 API key，启动即可用，key 写进 `.env.example` 的占位注释与本地 `.env`（本地 key 不进仓库）。

**应用侧**：

- 新依赖 `langfuse`（SDK v4，版本以 Context7 / PyPI 当时最新稳定为准）。
- 环境变量：`LANGFUSE_PUBLIC_KEY`、`LANGFUSE_SECRET_KEY`、`LANGFUSE_BASE_URL`（SDK 原生读取），外加 `LANGFUSE_ENABLED`（默认 false；未配 key 时也视为关闭）。`Settings` 读取，`.env.example` 补 ch09 段。
- **编译时挂一次回调**：`build_graph` 在 `compile(...)` 之后 `.with_config(callbacks=[handler])`（具体 API 以 Context7 为准；若 `with_config` 与 checkpointer / `astream` 的 config 合并有冲突，退到 runner 每次 `astream` 时传 callbacks，需先问用户）。关闭时不挂。
- **每轮一个根 span**：runner 在 `stream_turn` / `resume_turn` 里开 `start_as_current_observation(name="chat_turn")`，`propagate_attributes(session_id=conversation_id, user_id=user_id, tags=["ch09"])` 包住整次图运行；结束时把意图、路由、gate、`evidence_confidence`、`stop_reason` 写进根 span 的 metadata，并补 tag `intent:<intent>`。
- **意图归属 token 的做法**：因为 `propagate_attributes` 不回填、而意图要到 `classify_intent` 之后才知道，按意图统计不依赖子 observation 上的 tag，而是：Metrics API 按 `traceId` 汇总每条 trace 的 token（top-N 查询），再用 Observations API 取每条 trace 根 span 的 `intent` metadata，本地 join 后按意图求和。已核对（Context7）：这两个 v2 接口在**自部署 Langfuse v4** 上可用（v3 只能用 legacy 接口），所以部署必须是 v4。具体 dimension / filter 字段实现前按 API 参考再核，走不通则停下来问用户。
- **检索结果进 trace**：主图 `retrieve` / `retrieve_multi` 和 `self_check` 节点的输出本就是 LangGraph 节点输出，会被 CallbackHandler 记成 span 的 output；保证召回快照（见 §3）在节点返回值里，界面上即可看到每条片段与得分。
- 失败隔离：Langfuse 初始化失败、上报失败只打 WARNING，不影响聊天；测试里默认关闭。

**`make lf-tokens`**（`scripts/lf_token_by_intent.py`）：参数 `--days N`（默认 7），输出按意图汇总的表：trace 数、输入 / 输出 / 总 token、平均每轮 token、占比，降序；同时写 `evals/reports/tokens-by-intent-<ts>.md`。

### 2. 正式置信度检查：`evidence_confidence`

**位置不变**：仍在主图 `confidence_gate`（知识类 `retrieve` 之后、退款路径 `retrieve_multi` 之后，进 Agent 之前）。

**信号**（来自 hybrid_rerank 的精排结果，按线上现状取：知识类 `run()` 一次精排；退款路径 `run_many()` 本就是各查询召回合并后对 `standard_question` 只精排一次，同样只有一组结果。**不改 `run_many`，不动检索主链路**——builder 的决定）：

- `s1`：精排 Top1 相关性分（0–1）。
- `n_valid`：精排分 ≥ `KB_EVIDENCE_MIN_ITEM_SCORE` 的有效证据条数（上限截到 3 计）。
- `margin`：Top1 − Top2 分差（只有 1 条时取 `s1`）。
- `key`：Top1 是否命中关键条款（`knowledge_chunks.is_key_clause`，ch04 已有列；0/1）。课程列出的第四个信号，用户确认补入。

**组合**：`evidence_confidence = w1·s1 + w2·min(n_valid,3)/3 + w3·margin + w4·key`，权重和为 1；外加硬下限：没有结果时为 0。闸：`evidence_confidence < KB_EVIDENCE_MIN_CONFIDENCE` → weak → `fallback_reply` + 落池（source `retrieval_low_conf`，reason 写全部信号值与阈值）。

**校准**（数据类任务，用评估集代替 TDD）：新增 `evals/run_confidence_calibration.py`（`make eval-confidence`）——在 ch04 `rag_cases.jsonl` 上按**线上知识类路径**跑 hybrid_rerank 检索（只检索、不生成；每题整句 `query` 调一次 `run()`，E 桶也整句跑，不像 ch04 那样按 sub_query 拆——线上知识类就是整句检索；退款路径沿用同一阈值），对权重网格（步长 0.1）× 阈值网格（0.05–0.80，步长 0.05）× `KB_EVIDENCE_MIN_ITEM_SCORE`（{0.05,0.1,0.2}）求「D 桶拦截率」与「A/B/C/E 误拒率」；选取规则沿用 ch04：**误拒率 ≤ 5% 下 D 拦截率最高，平手取更简单（非零权重更少的优先）、更低的阈值**。报告写 `evals/reports/confidence-<ts>.md`，并给出与旧闸（仅 `s1 ≥ 0.05`）的对照；结论值写进 `.env.example` 注释和 `Settings` 默认值。若组合信号不优于旧闸，如实报告，由用户决定是否仍用组合。

**落点**：信号计算放 `app/knowledge/confidence.py`（纯函数，单测）；`PipelineResult` 增加 `confidence` 字段（信号 + 值），`status` 改由它判定；`KB_RERANK_MIN_SCORE` 退役为 deprecated（读到时 WARNING，同 ch03 `KB_MIN_SCORE` 的处理）。

### 3. 召回快照与三个入口

**快照格式**（`low_confidence_questions.retrieved_chunks` JSON）：`{"query": standard_question, "queries": [检索用到的全部查询], "confidence": {信号与值}, "items": [Top 5 {rank, chunk_id, section_path, question, answer, rerank_score, retrieval_score}]}`（`KB_SNAPSHOT_TOP_N=5`）。两条路径都只有一组精排结果，外形统一；`queries` 在退款路径列出扩展查询。`answer` 截断到 400 字。

**状态**：`TurnState` 新增 `retrieval_snapshot: dict | None`（`turn_input` 置 None），由 `retrieve` / `retrieve_multi` 写入（无论 strong / weak）。

**入口 1：检索证据置信度低** —— `confidence_gate` weak 时池子行带 `retrieved_chunks = retrieval_snapshot`。

**入口 2：生成前模型自评不够答** —— agent 子图新增入口节点 `self_check`（`START → self_check → agent_llm`）：
- 只在 `state["citations"]` 非空时调用 ch04 `SelfChecker`（复用 `app/knowledge/self_check.py` 和提示词，超时 `KB_SELF_CHECK_TIMEOUT_SECONDS`，超时 / 异常视为 useful，与 ch04 一致）。
- 整轮二元判断（builder 的决定）：新图每轮只有一包证据，作为一次「调用」交给 `SelfChecker`，不做按子问题的部分拒答。判不够答：`state` 记 `self_check_refused = {question, reason}`；`assemble_model_input` 在 materials 之后追加 ch04 `refusal_instruction` 同款系统消息（模型明确说确认不了、不加角标、提议转人工 / 工单）；池子行 source `self_check`，带快照。
- 这一轮 citations 照常发给前端吗？不发：被拒答的证据不展示角标弹窗（`log_turn` 在 `self_check_refused` 时跳过 citations 事件）。
- ch04 `ChatService` / `get_chat_service` 已无路由使用，本章不动它，只在 dev-notes 记一笔（是否删除留给用户）。

**入口 3：用户 👎**：
- `done` SSE 事件增加 `message_id`（本轮最终 assistant 消息的 MySQL id；没有则缺省）；`GET /conversations/{id}/messages` 已带 id，历史消息也能点。
- 新接口 `POST /conversations/{conversation_id}/feedback` `{user_id, message_id, rating: "up"|"down"}`：校验会话归属与消息属于该会话且 role=assistant；`up` 只记日志（不落表，前端已锁定一次选择）；`down` → 找该 assistant 消息之前最近的 user 消息作 `raw_question`，落池 source `user_feedback`，同一 `message_id` 重复 👎 幂等（以 reason 里记 `message_id=<id>` 判重）。
- **尽力回捞快照**：从 LangGraph checkpointer 的状态历史（`aget_state_history`）里找到 `log_turn` 写入了该 message_id 的那一步，取其 `retrieval_snapshot`；找不到（checkpoint 被清、该轮没走检索——闲聊、业务数据类）则 `retrieved_chunks = NULL`。
- 也在 trace 上留痕：根 span 记有 Langfuse trace id 时，👎 同时给该 trace 打一个 `user_feedback` score（值 0）；拿不到 trace id 就跳过（尽力而为，不阻塞落池）。trace id 与 message_id 的对应记在 `log_turn` 的状态里（`turn_trace_id`）。

### 4. 飞轮流水线

`app/flywheel/`：

- **标准化 + 查重，模型一次输出**（按课程做法，用户确认）：
  - `candidates.py`：先用 BGE-M3 粗筛候选——对原话求向量，与 `review_queue` **全部状态**（待审 / 通过 / 驳回，按课程「排队中 + 已审完」）行的 `normalized_question` 向量算相似度取 Top-5（嵌入按需算，行数少不建索引；进程内缓存 id→向量）。
  - `normalizer.py`：一次 LLM 结构化输出 `{normalized_question, suggested_answer, matched_question_id | null}`。口语、带情绪的原话 → 标准 FAQ 式问题（英文，与知识库一致）；同时对照候选判断是否同一个意思，命中返回候选 id，否则 null（返回不在候选里的 id 视为 null）。示例答案只供审核人参考，提示词要求「不知道就写 '(needs human answer)'，不编政策数字」。
  - 验证（Prompt 类，用标注样例代替 TDD）：`evals/flywheel_cases.jsonl` 标注 ~30 条（口语、带情绪、多问一句、中英混杂；带候选的同义 / 近而不同——如「退款多久」vs「退货期限」——/ 无候选），`make eval-flywheel` 报：改写保义、成问句、无编造数字（裁判或规则），查重准确率；报告落 `evals/reports/`。
- `service.py`：`process(lcq_id)`：读池子行 → 粗筛候选 → 一次调用 → 按命中行的状态处理：
  - 未命中：新建 `review_queue` 行（`ai_suggested_answer` = 示例答案）。
  - 命中「待审」：`occurrence_count += 1`。
  - 命中「驳回」：`occurrence_count += 1`，状态不变（垃圾 / 不补的问题不再回到队列）。
  - 命中「通过」：**复发回退**——`occurrence_count += 1`，状态退回「待审」，`approved_answer` 保留。补过了却仍被三个入口之一拦下，说明「写进库了但没检到 / 答得不对」，要重新审。复发不加列判断：`review_status='待审' AND approved_answer IS NOT NULL` 即复发（同 ch04 `faith_cases` 的复发处理思路），审核页标「复发」并展示上次核准答案。
  - 最后回写 `low_confidence_questions.matched_review_id`。同一事务内完成队列写入与回写；`matched_review_id` 已非空则跳过（幂等）。并发：同一进程内用 asyncio 锁串行处理（查重需要看到前一条刚建的行）。
- 触发：`MessageRepository.append_turn` 返回新建池子行 id；`log_turn` 与 feedback 接口落池后 `asyncio.create_task(flywheel.process(id))`，任务持有引用防 GC，异常只打日志。
- `make flywheel-backfill`：处理所有 `matched_review_id IS NULL` 的行。

**审核**（`app/api/routes/review.py`，前缀 `/review`）：
- 审核依据（课程的三道闸，审核页上作为提示展示，不加列）：**垃圾过滤**（乱打、测试输入、不当言论 → 驳回）、**时效**（活动规则这类会随时间变错的 → 驳回，由运营上下架或 Agent 调工具实时查）、**频次**（低频一次性问题不补 → 驳回或留待审）。
- `GET /review/queue?status=待审`：列表（标准化问题、出现次数、示例答案、状态、是否复发、时间），按出现次数降序。
- `GET /review/queue/{id}`：详情，含归并进来的所有原话（`low_confidence_questions` where `matched_review_id=id`：原话、入口、reason、时间、`retrieved_chunks`）。
- `POST /review/queue/{id}/approve {approved_answer}`：答案必填（默认用示例答案预填，审核人改）。走 ch03 落库：`KnowledgeService.add_manual(text, content_type="faq", vectorize=True)`，`text` 按 ch03 manual FAQ 格式拼「Q: normalized_question / A: approved_answer」（具体格式以 `app/knowledge/chunker.py` 的 faq 解析为准）；成功后状态 → 通过、写 `approved_answer`；然后后台触发一轮检索段评估（§5）。ch03 判重复（已存在同指纹）时照常标通过并在响应里说明。
- `POST /review/queue/{id}/reject`：状态 → 驳回。
- 复发行再次通过：再走一次 ch03 落库（审核人可改写答案或问法，帮检索命中）；ch03 指纹判重复时如实说明。

**鉴权**：沿用现有 kb 管理接口的做法（本地演示无登录）。

### 5. 自动化评估流水线

- `evals/run_eval_pipeline.py`（`make eval-run`，参数 `--retrieval-only`、`--trigger 手动`）：跑 ch04 `rag_cases.jsonl` 全集，指标函数复用 `rag_metrics`（Recall@K、MRR）与 ch04 忠实度裁判（`build_real_judge`）。
  - **检索段**：每题整句调线上 `RetrievalPipeline.run()`（hybrid_rerank），与 §2 校准口径一致。
  - **生成段（用户选 C：只驱动线上知识段）**：每题走线上知识段——`pipeline.run` → 正式置信度闸（`evidence_confidence`）→ 强证据进 agent 子图（含本章 `self_check`，用线上 Agent Prompt）→ 回答交裁判判 Faithfulness；闸拦下或自评拒答的题按 ch04 生成指标的拒答口径计（不进 Faithfulness 分母，另记拒答率）。跳过指代改写与意图分类；不经 checkpointer、不写 MySQL 历史、不落池、不触发飞轮（以构造最小 `TurnState` 直接调用编译好的 agent 子图实现，stream writer 用空实现）。不再依赖 ch04 `ChatService`。`metrics` JSON：`{"recall_at_5", "recall_at_10", "mrr", "faithfulness"|null, "strategy":"hybrid_rerank", "retrieval_only": bool, "git_sha", "kb_chunks"}`；落 `eval_runs` 一行（`dataset_size` = 实际跑的条数）。
- 审核通过后自动跑 `--retrieval-only`：在服务进程内后台任务调用同一入口函数；同一时刻只跑一轮（新触发在已有一轮进行中时合并为「跑完再跑一次」）。
- **趋势**：`GET /review/eval-runs` 返回按时间排序的轮次；`make eval-trend` 打印表格，每个指标列标出相对上一轮（同类轮次）的升降，下滑超过 1 个百分点标 ▼。前端趋势图放在审核后台页的第二个标签（Vibe Coding 阶段做）。

### 6. 前端（Vibe Coding，不走流程）

- 聊天页 `app/web/index.html`：👎 调 `/conversations/{id}/feedback`，失败时提示可重试；👍 也上报（只记日志）。
- 新页 `app/web/review.html`（`/review` 挂静态页）：待审列表（标准化问题、出现次数、示例答案、通过 / 驳回；通过时弹出可编辑的核准答案）；点开行看详情（归并原话 + 每条的召回片段与得分）；第二标签显示 `eval_runs` 趋势。具体样子由用户描述、迭代改。

### 7. 数据库

- `db/init/08_ch09_flywheel.sql` = 用户给定 DDL 原文；`make db-migrate-ch09`（同 ch07 的做法）。
- `app/db/models.py`：新增 `ReviewQueue`、`EvalRun`；`LowConfidenceQuestion` 加 `retrieved_chunks`、`matched_review_id`。SQLite 测试库下 ENUM / JSON 按现有模型的处理方式。

## 交给 builder 决定的

- 各模块内部函数拆分、测试替身的写法（沿用 `tests/fakes.py`、`tests/knowledge/fakes.py` 的风格）。
- Langfuse compose 的具体端口号（不冲突即可）与镜像小版本。
- 标准化 / 查重提示词的措辞（以 `make eval-flywheel` 通过为准）。
- `make eval-trend` 的表格样式。

## 验收

1. Langfuse 里点开任意一条请求，看到完整链路（节点、prompt、工具调用、检索片段、token、耗时）。
2. 问一个知识库没有的、会被分到知识类的问题，拿到兜底话术；该问题出现在待审队列；审核页点开能看到用户原话和当时的召回片段。（注意：被意图分到 `other` / 闲聊的问题走固定话术，不属于三个入口，演示题要选知识类。）
3. 审核页点通过后，同一个问题再问能答对。
4. 聊天页对一条回答点 👎，该轮用户问题落池，标准化查重后出现在待审队列。
5. `make lf-tokens` 输出按意图汇总的 token 花销，最烧钱的意图一眼可见。
6. `eval_runs` 至少两轮（一轮全量、一轮审核通过后自动的检索段），`make eval-trend` 能对比趋势。

## 附录 A：用户给定建表 DDL（原文，实现时原样落 `db/init/08_ch09_flywheel.sql`）

```sql
-- =============================================================
-- ch09 · 可观测性与数据飞轮 · 建表 DDL
-- 本章新建:review_queue(待审队列,标准化去重后的知识缺口)
--          eval_runs(自动化评估流水线每轮结果,连起来看趋势)
-- 并给 ch04 的 low_confidence_questions 加两列:
--   matched_review_id 记这条原话查重后归并到哪个缺口
--   retrieved_chunks  存落池时的召回片段快照,审核页给人看
-- 建表顺序:先 CREATE review_queue,再 ALTER low_confidence_questions 加外键指向它
-- =============================================================

-- 确保中文 ENUM 定义值/DEFAULT/COMMENT 按 utf8mb4 解析
-- (否则 latin1 默认的 mysql client 会把中文 double-encode,ENUM 值存成乱码)
SET NAMES utf8mb4;

-- 待审队列:一行 = 一个去重后的知识缺口;查重命中就累加 occurrence_count,不新建行
CREATE TABLE review_queue (
  id                  BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '缺口主键,也是查重命中要返回的 matched_question_id',
  normalized_question VARCHAR(512)    NOT NULL                COMMENT '标准化后的 FAQ 式问题',
  ai_suggested_answer TEXT            NULL                    COMMENT '模型生成的示例答案,备查',
  occurrence_count    INT UNSIGNED    NOT NULL DEFAULT 1      COMMENT '出现次数,查重命中累加,越高越该优先补',
  review_status       ENUM('待审','通过','驳回') NOT NULL DEFAULT '待审' COMMENT '人工审核状态',
  approved_answer     TEXT            NULL                    COMMENT '审核通过时补的核准答案,走 ch03 落库流程写回知识库',
  created_at          DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '首次入队时间',
  updated_at          DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
  PRIMARY KEY (id),
  KEY idx_review_status (review_status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='飞轮待审队列';

-- 评估轮次:一行 = 评估流水线跑完的一轮,各指标分数收进 metrics JSON,按时间连起来就是趋势线
CREATE TABLE eval_runs (
  id           BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '评估轮次主键',
  triggered_by ENUM('定时','手动') NOT NULL DEFAULT '定时' COMMENT '这轮怎么起的:定时任务,或某次改动后手动跑',
  dataset_size INT UNSIGNED    NOT NULL                COMMENT '这轮跑的评估集条数',
  metrics      JSON            NOT NULL                COMMENT '各指标分数,如 {"recall_at_k":0.82,"mrr":0.71,"faithfulness":0.90}',
  created_at   DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '跑完落表时间',
  PRIMARY KEY (id),
  KEY idx_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='自动化评估流水线轮次结果';

-- 原话流水记归并落点:标准化查重后指向 review_queue 里的缺口行,NULL 表示尚未处理
-- 再存一份落池当时的召回片段快照(Top 几条的原文和得分),没走检索的入口为 NULL
ALTER TABLE low_confidence_questions
  ADD COLUMN retrieved_chunks  JSON            NULL COMMENT '落池时的召回片段快照:Top 几条的原文与得分,审核页展示用;没走检索为 NULL' AFTER reason,
  ADD COLUMN matched_review_id BIGINT UNSIGNED NULL COMMENT '查重后归并到的缺口,指向 review_queue.id' AFTER retrieved_chunks,
  ADD KEY idx_matched_review_id (matched_review_id),
  ADD CONSTRAINT fk_lcq_review FOREIGN KEY (matched_review_id) REFERENCES review_queue (id) ON DELETE SET NULL;
```
