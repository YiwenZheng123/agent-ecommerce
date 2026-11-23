# ch09 可观测性与数据飞轮 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 自部署 Langfuse 照亮每条请求并按意图算 token 账；三个入口把答不上的问题连同召回快照送进问题池，后台标准化查重进待审队列，审核通过写回知识库；评估流水线每次改动后跑一轮、落 `eval_runs` 看趋势。

**Architecture:** 主图结构不变：`confidence_gate` 换成多信号 `evidence_confidence`；agent 子图入口加 `self_check`；`log_turn` 落池后起后台飞轮任务（`app/flywheel/`）；新增 `/api/conversations/{id}/feedback` 与 `/api/review/*`；Langfuse 回调在 `build_graph` 编译时挂一次，runner 每轮开根 span 记意图；评估 CLI 复用 ch04 指标、只驱动线上知识段。

**Tech Stack:** FastAPI、SQLAlchemy async（MySQL / 测试用 SQLite）、LangChain Core、LangGraph 1.2、Milvus、BGE-M3 + bge-reranker-v2-m3、Langfuse v4 自部署 + Python SDK v4、pytest。

**Spec:** `docs/superpowers/specs/2026-11-23-ch09-observability-flywheel-design.md`

## Global Constraints

- 涉及 FastAPI / SQLAlchemy / LangChain / LangGraph / Milvus / Langfuse 的任何调用，动手前先用 Context7 查最新官方文档与接口定义（Langfuse 用 `/langfuse/langfuse-docs`、`/langfuse/langfuse-python`），不凭记忆写；查到与 spec 冲突或走不通，停下来问用户，不自行换方案。
- 技术选型定死：Langfuse 开源自部署（服务端 v4），链路数据不出本机。
- 建表 DDL 原样取自 spec 附录 A，不改结构；ENUM 值是中文：`review_status` ∈ {`待审`,`通过`,`驳回`}，`triggered_by` ∈ {`定时`,`手动`}（本章只写 `手动`）。
- 可观测性是旁路：Langfuse 关闭 / 初始化失败 / 上报失败只打 WARNING，聊天、评估、飞轮照常。
- 飞轮与评估永不阻塞用户这一轮：一律 `asyncio.create_task`，任务引用保存在集合里防 GC，异常只打日志。
- 日志里不写用户原话、工具结果、答案原文（沿用 `log_turn` 的规则），只写 id、计数、分数。
- Prompt / 数据类任务（Task 5、9）用评估集或标注样例跑一遍代替 TDD，其余照走 TDD；前端（Task 15）Vibe Coding，不走 TDD / review。
- 每个任务完成后在 `dev-notes/ch09.md` 追记一段（关键原话、产出与提交、拒绝 / 纠偏、翻车与返工），不许收尾时一次性补。
- 测试默认 `-m "not mysql and not milvus and not gpu"`；需要真实后端的验证在任务里单独写命令。
- 下载 / 模型 / 缓存目录留在 F: 盘。
- 新环境变量都进 `.env.example` 的 `# Chapter 9` 段，带一行注释。

## Review Focus

1. **👎 一条拿不到快照的旧回答**（checkpoint 已被 `make ctx-reset` 清掉，或该轮是闲聊 / 业务类）：仍应落池（`retrieved_chunks = NULL`）、进飞轮、返回 200，不报错。→ Task 7 `test_feedback_down_without_checkpoint_still_pools`。
2. **飞轮模型返回的 `matched_question_id` 不在候选里 / 结构化输出失败 / 超时**：越界 id 当 null 新建一行；调用失败则该池子行保持 `matched_review_id IS NULL`，留给 `make flywheel-backfill`，不写半行。→ Task 10 `test_process_ignores_match_outside_candidates`、`test_process_failure_leaves_row_unmatched`。
3. **两条同义问题几乎同时落池**：串行处理，结果是一行 `occurrence_count = 2`，不是两行。→ Task 10 `test_concurrent_same_question_merges`。
4. **审核页连点两次「通过」，或对已驳回行点通过**：第二次返回 409，知识库只写一次。→ Task 11 `test_approve_twice_conflicts`。
5. **审核通过时 Milvus 不可用**：行已写进 MySQL（pending），状态照常改「通过」，响应说明未向量化，且不触发检索段评估（评估会得到过时分数）。→ Task 11 `test_approve_vectorize_failure_keeps_approval`。

---

## File Structure

| 文件 | 职责 |
|---|---|
| `db/init/08_ch09_flywheel.sql` | 附录 A DDL 原文 |
| `app/db/models.py` | + `ReviewQueue`、`EvalRun`；`LowConfidenceQuestion` + 两列 |
| `app/repositories/messages.py` | `LowConfidenceRow` + `retrieved_chunks`；`append_turn` 返回池子行 id |
| `app/knowledge/confidence.py` | 新：信号与 `evidence_confidence` 纯函数、`ConfidencePolicy` |
| `app/knowledge/pipeline.py` | `Evidence.is_key_clause`、`PipelineResult.confidence`、按 policy 判 status |
| `app/knowledge/snapshot.py` | 新：`PipelineResult` → 快照 dict |
| `app/graph/state.py`、`nodes.py`、`refund.py`、`agent.py`、`builder.py` | 快照、入口 1、入口 2、log_turn 返回 message_id / 池子 id |
| `app/graph/runner.py` | `TurnDone` 事件、根 span、`snapshot_for_message` |
| `app/api/routes/feedback.py` | 新：👎 接口 |
| `app/flywheel/{candidates,normalizer,service}.py`、`app/prompts/flywheel.py` | 新：飞轮 |
| `app/repositories/review.py` | 新：`review_queue` / 池子行 / `eval_runs` 读写 |
| `app/api/routes/review.py` | 新：审核接口与趋势接口 |
| `app/observability/langfuse.py` | 新：开关、handler、根 span、打分，全部失败隔离 |
| `evals/run_confidence_calibration.py`、`evals/run_flywheel_eval.py`、`evals/flywheel_cases.jsonl`、`evals/run_eval_pipeline.py`、`evals/eval_trend.py` | 新：校准 / 飞轮 Prompt 评估 / 流水线 / 趋势 |
| `scripts/lf_token_by_intent.py` | 新：按意图 token 汇总 |
| `docker-compose.langfuse.yml` | 新：Langfuse v4 栈 |
| `app/web/index.html`、`app/web/review.html` | 前端（Vibe Coding） |
| `scripts/demo_ch09.ps1` | 端到端演示 |

---

### Task 1: 数据库：DDL、模型、池子行写入

**Files:**
- Create: `db/init/08_ch09_flywheel.sql`
- Modify: `app/db/models.py`, `app/repositories/messages.py`, `Makefile`（`db-migrate-ch09`，同 `db-migrate-ch07` 写法；加进 `.PHONY` 与 help）
- Test: `tests/db/test_models.py`, `tests/repositories/test_messages.py`

**Interfaces:**
- Produces:
  - `ReviewQueue`（`review_queue`）：`id, normalized_question: str, ai_suggested_answer: str|None, occurrence_count: int=1, review_status: str='待审', approved_answer: str|None, created_at, updated_at`；ENUM 名 `review_status`。
  - `EvalRun`（`eval_runs`）：`id, triggered_by: str='定时', dataset_size: int, metrics: dict (JSON), created_at`。
  - `LowConfidenceQuestion` + `retrieved_chunks: dict|None (JSON)`、`matched_review_id: int|None`（FK `review_queue.id`，`ondelete="SET NULL"`，FK 名 `fk_lcq_review`，索引 `idx_matched_review_id`）。
  - `LowConfidenceRow(raw_question, source, reason, retrieved_chunks: dict | None = None)`。
  - `MessageRepository.append_turn(...) -> TurnIds`，`@dataclass(frozen=True) class TurnIds: messages: dict[int, int]; pool: list[int]`。所有调用方（`nodes.make_log_turn`、`runner.create_ticket` 等）改用 `.messages`。
  - `MessageRepository.add_pool_row(conversation_id: int | None, row: LowConfidenceRow) -> int`（feedback 用，单独提交）。

- [ ] **Step 1: 写失败测试**
  - `test_review_queue_defaults`：插入只给 `normalized_question` → `occurrence_count == 1`、`review_status == "待审"`。
  - `test_lcq_snapshot_and_match_roundtrip`：池子行带 `retrieved_chunks={"query":"q","items":[]}`、`matched_review_id` 指向一条 `ReviewQueue` → 读回相等。
  - `test_append_turn_returns_pool_ids`：一轮 2 条消息 + 2 条 `LowConfidenceRow`（一条带快照）→ `len(ids.pool) == 2`、库里快照列相等、`ids.messages` 键为 0、1。
  - `test_add_pool_row`：返回 id，`source == "user_feedback"`。
- [ ] **Step 2:** `uv run pytest tests/db tests/repositories/test_messages.py -q` → 新测试 FAIL。
- [ ] **Step 3:** 写 `08_ch09_flywheel.sql`（附录 A 原文）、模型、`TurnIds`、`add_pool_row`，更新全部 `append_turn` 调用方。
- [ ] **Step 4:** `uv run pytest -q` 全绿。
- [ ] **Step 5:** 真实库迁移：`make db-up` 后 `make db-migrate-ch09`，`docker compose exec -T mysql mysql -ucs -pcs customer_service -e "SHOW CREATE TABLE review_queue\G"` 看到中文 ENUM 不乱码。
- [ ] **Step 6:** 提交 `feat(ch09): review_queue / eval_runs tables, pool rows carry snapshots`；追记 dev-notes。

### Task 2: `evidence_confidence` 纯函数与检索管线接入

**Files:**
- Create: `app/knowledge/confidence.py`
- Modify: `app/knowledge/pipeline.py`, `app/core/config.py`, `app/api/deps.py`（`get_pipeline` 传 policy）, `.env.example`
- Test: `tests/knowledge/test_confidence.py`, `tests/knowledge/test_pipeline.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class ConfidencePolicy: w_top1: float; w_count: float; w_margin: float; w_key: float; min_item_score: float; threshold: float`；`@classmethod legacy(cls, min_rerank_score: float) -> ConfidencePolicy` = `(1,0,0,0, min_item_score=0.0, threshold=min_rerank_score)`；构造时权重和 ≠ 1（容差 1e-6）或任一 < 0 → `ValueError`。
  - `@dataclass(frozen=True) class Confidence: top1: float; n_valid: int; margin: float; key: bool; value: float; threshold: float; def to_dict(self) -> dict`。
  - `evidence_confidence(rerank_scores: Sequence[float], top1_key: bool, policy: ConfidencePolicy) -> Confidence`：空序列 → 全 0、`value=0.0`；`n_valid` = 分数 ≥ `min_item_score` 的条数；`margin` = top1 − top2（只有 1 条取 top1）；`value = w_top1·top1 + w_count·min(n_valid,3)/3 + w_margin·margin + w_key·key`。
  - `is_sufficient(c: Confidence) -> bool` = `c.value >= c.threshold`。
  - `Evidence` + `is_key_clause: bool`（取 `row.is_key_clause`）；`PipelineResult` + `confidence: Confidence | None = None`（非 hybrid_rerank 策略为 None）。
  - `RetrievalPipeline(..., min_rerank_score: float, policy: ConfidencePolicy | None = None)`：`policy=None` → `ConfidencePolicy.legacy(min_rerank_score)`（旧测试、ch04 评估零改动）；`hybrid_rerank` 且 `gate` 时 status 由 `is_sufficient` 决定；新属性 `policy`。
  - Settings：`kb_evidence_w_top1/w_count/w_margin/w_key: float`、`kb_evidence_min_item_score: float`、`kb_evidence_min_confidence: float`，默认先取 legacy 等价值（1,0,0,0 / 0.0 / 0.05），Task 3 校准后改；`kb_rerank_min_score` 读到非默认值时启动打 WARNING「deprecated, use KB_EVIDENCE_*」。

- [ ] **Step 1: 写失败测试**（`test_confidence.py`）
  - `test_empty_scores_zero`：`evidence_confidence([], False, p).value == 0.0` 且 `is_sufficient` False（threshold 0.05）。
  - `test_signals`：分数 `[0.9, 0.4, 0.02]`、`min_item_score=0.1`、key True → `n_valid==2`、`margin==pytest.approx(0.5)`、权重 (0.4,0.3,0.2,0.1) 时 `value == pytest.approx(0.4*0.9+0.3*2/3+0.2*0.5+0.1)`。
  - `test_single_item_margin_is_top1`。
  - `test_legacy_matches_old_gate`：legacy(0.05) 下 0.049 不足、0.05 足够。
  - `test_policy_rejects_bad_weights`：和为 0.9 → `ValueError`。
  - `test_pipeline.py::test_pipeline_attaches_confidence`：fake pipeline 跑 hybrid_rerank → `result.confidence.top1 == result.top_score`；`test_pipeline_policy_decides_status`：policy threshold 设到高于 top1 → `status == "low_confidence"`。
- [ ] **Step 2:** `uv run pytest tests/knowledge -q` → 新测试 FAIL。
- [ ] **Step 3:** 实现；`_finish` 用 `rerank_scores` 与 `items[0].is_key_clause` 算。
- [ ] **Step 4:** `uv run pytest -q` 全绿。
- [ ] **Step 5:** 提交 `feat(ch09): multi-signal evidence_confidence behind the existing gate`；追记 dev-notes。

### Task 3: 用 ch04 评估集校准 `evidence_confidence`（数据任务，评估代替 TDD）

**Files:**
- Create: `evals/run_confidence_calibration.py`
- Modify: `Makefile`（`eval-confidence`）、`app/core/config.py`（默认值）、`.env.example`
- Test: `tests/evals/test_confidence_calibration.py`（只测纯函数部分）

**Interfaces:**
- Consumes: Task 2 `evidence_confidence`、`ConfidencePolicy`；`evals/rag_metrics.MAX_FALSE_REFUSAL`、`D_BUCKET`。
- Produces: `grid_search(cases: list[CaseScores], *, weight_step=0.1, thresholds=THRESHOLDS, item_floors=(0.05,0.1,0.2)) -> CalibrationResult`；`CaseScores(id, bucket, rerank_scores: list[float], top1_key: bool)`；`CalibrationResult(best: ConfidencePolicy, block_rate, false_refusal_rate, fallback: bool, legacy_row: SweepRow)`。

- [ ] **Step 1:** 纯函数测试：`test_grid_prefers_simpler_on_tie`（构造 4 个 case，组合与 legacy 同效 → 选 legacy 形 (1,0,0,0)）；`test_grid_respects_false_refusal_cap`（误拒率 > 5% 的组合不被选）。FAIL → 实现 → PASS。
- [ ] **Step 2:** 实现 CLI：每题整句 `pipeline.run(query, rewrite=True)`（真实 hybrid_rerank，E 桶也整句），记 rerank 分与 top1 key；网格 = 权重四元组（步长 0.1、和为 1）× 阈值 0.05–0.80 步长 0.05 × item floor {0.05,0.1,0.2}；选择规则：误拒率 ≤ 5% 下 D 拦截率最高，平手取非零权重更少、阈值更低；无合格则取误拒率最低（标 FALLBACK）。报告 `evals/reports/confidence-<ts>.md`：最优组合、Top 10 组合、legacy 对照行、各桶误拒明细。
- [ ] **Step 3:** 跑：`make db-up` 后 `make eval-confidence`（需 MySQL、Milvus、GPU）。期望：报告生成，给出推荐值与 legacy 对照。
- [ ] **Step 4:** 推荐组合优于 legacy（D 拦截率更高且误拒率 ≤ 5%）→ 写进 Settings 默认值与 `.env.example` 注释（注明校准日期与报告文件）；**不优于 legacy → 停下来把报告给用户，由用户决定**。
- [ ] **Step 5:** `uv run pytest -q` 全绿；提交 `feat(ch09): calibrate evidence_confidence on the ch04 eval set`；dev-notes 记校准数字。

### Task 4: 召回快照与入口 1（检索证据低）

**Files:**
- Create: `app/knowledge/snapshot.py`
- Modify: `app/graph/state.py`, `app/graph/nodes.py`, `app/graph/refund.py`, `app/core/config.py`（`kb_snapshot_top_n: int = 5`）
- Test: `tests/knowledge/test_snapshot.py`, `tests/graph/test_graph.py`, `tests/graph/test_refund_flow.py`

**Interfaces:**
- Consumes: Task 1 `LowConfidenceRow.retrieved_chunks`；Task 2 `PipelineResult.confidence`。
- Produces:
  - `build_snapshot(result: PipelineResult, top_n: int, answer_chars: int = 400) -> dict` → `{"query": result.standard_question, "queries": list(result.queries) or [result.standard_question], "confidence": result.confidence.to_dict() | None, "items": [{"rank","chunk_id","section_path","question","answer","rerank_score","retrieval_score"}]}`，`answer` 截到 400 字符。
  - `TurnState` + `retrieval_snapshot: dict | None`、`evidence_confidence: float | None`（`turn_input` 置 None）；`retrieve` / `retrieve_multi` 无论 strong / weak 都写入。
  - `make_retrieve(pipeline, snapshot_top_n: int)`、`make_retrieve_multi(pipeline, snapshot_top_n: int)`；`GraphDeps` + `snapshot_top_n: int`。
  - `confidence_gate` weak 池子行 dict 增加 `"retrieved_chunks": state["retrieval_snapshot"]`；reason 改为写全部信号与阈值：`low_conf_reason` 新增可选 `confidence` 参数，有则输出 `evidence_confidence 0.12 < 0.30 (top1 0.10, valid 1, margin 0.10, key 0); standard question: …`。

- [ ] **Step 1:** 失败测试：`test_snapshot_shape_and_truncation`（6 条证据、top_n=5 → 5 条，answer 长 500 → 400）；`test_graph.py::test_weak_gate_pools_with_snapshot`（知识类低分 → 池子行 `retrieved_chunks["items"]` 非空、`source=="retrieval_low_conf"`、reason 含 `evidence_confidence`）；`test_refund_flow.py::test_refund_weak_gate_snapshot_lists_queries`（`queries` 含扩展查询）。
- [ ] **Step 2:** 跑 → FAIL。**Step 3:** 实现。**Step 4:** `uv run pytest -q` 全绿。
- [ ] **Step 5:** 提交 `feat(ch09): retrieval snapshot in state, low-evidence entry pools it`；dev-notes。

### Task 5: 入口 2：agent 子图入口 `self_check`

**Files:**
- Modify: `app/graph/agent.py`, `app/graph/state.py`, `app/graph/nodes.py`（`log_turn`）, `app/api/deps.py`（`build_agent_graph` 传 self_checker）
- Test: `tests/graph/test_agent.py`, `tests/graph/test_graph.py`

**Interfaces:**
- Consumes: `app.knowledge.self_check.build_self_checker`、`SelfChecker`、`FaqCall`（`app.services.faq_turn`）；Task 4 `retrieval_snapshot`。
- Produces:
  - `build_agent_graph(..., self_checker: SelfChecker | None)`；子图 `START → self_check → agent_llm`。
  - `self_check` 节点：`state["citations"]` 为空 → 原样返回（不调用）；否则把整包证据组成一个 `FaqCall(call_id="evidence", question=state["standard_question"], payload={"items": state["citations"]})` 调 `self_checker(state["user_message"], [call])`；`useful=False` → 返回 `self_check_refused={"question": standard_question, "reason": reason}` 并追加池子行 `{"raw_question": user_message, "source": "self_check", "reason": reason, "retrieved_chunks": retrieval_snapshot}`。
  - `TurnState` + `self_check_refused: dict | None`（`turn_input` 置 None）。
  - `assemble_model_input`：`self_check_refused` 非 None 时，在 materials 之后追加 `refusal_instruction` 同款 SystemMessage（复用 `faq_turn.refusal_instruction` 的文本：构造 `FaqOutcome([], [("evidence","self_check",reason)], [], [question])` 传入）。
  - `log_turn`：`self_check_refused` 非 None 时不发 `citations` 事件。
- 验证用例（同时是 TDD 测试，self_checker 用替身）：
- [ ] **Step 1:** 失败测试：`test_self_check_skipped_without_evidence`（业务类：checker 未被调用）；`test_self_check_refusal_pools_and_instructs`（checker 返回 useful=False → 模型输入含 "NOT sufficient"、池子 `source=="self_check"` 带快照、无 citations 事件）；`test_self_check_failure_fails_open`（checker 抛错 → 正常回答、无池子行，用真实 `build_self_checker` + 抛错的 fake model）。
- [ ] **Step 2:** FAIL → **Step 3:** 实现 → **Step 4:** `uv run pytest -q` 全绿。
- [ ] **Step 5:** 真实验证（Prompt 沿用 ch04，不改；只验证接线）：`make dev` 后用 `scripts/payloads/chat_out_of_kb.json` 等发几条，`log/app.log` 的 turn 行里 trace 含 `self_check`；dev-notes 记一条自评拒答实例（只记 id 与 reason）。
- [ ] **Step 6:** 提交 `feat(ch09): self-check at the agent subgraph entry, refusals pooled`；dev-notes（记一句：`ChatService`/`get_chat_service` 未动，是否删除留给用户）。

### Task 6: 本轮 message_id 上 `done` 事件

**Files:**
- Modify: `app/graph/nodes.py`（`log_turn`）, `app/graph/runner.py`, `app/api/routes/chat.py`, `app/core/sse.py`
- Test: `tests/graph/test_runner.py`, `tests/api/test_chat.py`

**Interfaces:**
- Produces:
  - `log_turn` 返回值加 `turn_message_id: int | None`（本轮最后一条 assistant 转录消息的 DB id）与 `turn_pool_ids: list[int]`（`TurnIds.pool`）；二者进 `TurnState`，`turn_input` 置 None / []。
  - runner 在流末尾读最终状态，产出 `TurnDone(message_id: int | None, pool_ids: list[int])`（GraphEvent 新成员，Paused 时不产出）。
  - `done_event(conversation_id, paused=False, message_id: int | None = None)`：`message_id` 非 None 才写进 data。
- [ ] **Step 1:** 失败测试：`test_stream_turn_yields_turn_done_with_message_id`；`test_chat_done_carries_message_id`（API 层 parse_sse 的 done data 有 `message_id`）。
- [ ] **Step 2–4:** FAIL → 实现 → 全绿。
- [ ] **Step 5:** 提交 `feat(ch09): done event carries the turn's assistant message id`；dev-notes。

### Task 7: 入口 3：👎 反馈接口与快照回捞

**Files:**
- Create: `app/api/routes/feedback.py`
- Modify: `app/graph/runner.py`（`snapshot_for_message`）, `app/schemas/chat.py`（`FeedbackRequest`）, `app/main.py`（挂路由）, `app/repositories/messages.py`（`find_turn_question`）
- Test: `tests/api/test_feedback.py`, `tests/graph/test_runner.py`

**Interfaces:**
- Consumes: Task 1 `add_pool_row`；Task 4 `retrieval_snapshot`；Task 6 `turn_message_id`；Task 10 `Flywheel.schedule`（本任务先以可选依赖注入，`None` 时跳过）。
- Produces:
  - `POST /api/conversations/{conversation_id}/feedback`，body `FeedbackRequest(user_id: str 1..64 stripped, message_id: int ≥1, rating: Literal["up","down"])` → `{"pooled": bool, "pool_id": int | None}`。
  - 校验：会话归属（复用 `deps._owned_conversation` 的 404 规则）；消息属于该会话且 `role=="assistant"`，否则 404。
  - `MessageRepository.find_turn_question(conversation_id, assistant_message_id) -> str | None`：该 assistant 消息之前最近一条 user 消息内容。
  - 幂等：已有 `source="user_feedback"` 且 `reason == f"message_id={message_id}"` 的行 → 返回 `{"pooled": False, "pool_id": 已有 id}`。
  - `GraphRunner.snapshot_for_message(conversation_id: int, message_id: int) -> dict | None`：遍历 `aget_state_history(thread_config(...))`，找 `values["turn_message_id"] == message_id` 的快照，返回其 `retrieval_snapshot`；异常 / 找不到 → None。
  - `rating=="up"` 只打 `feedback up conversation=… message=…` 日志。
- [ ] **Step 1:** 失败测试：`test_feedback_down_pools_with_snapshot`；`test_feedback_down_without_checkpoint_still_pools`（Review Focus 1：runner 返回 None → `retrieved_chunks` 为 NULL、200）；`test_feedback_down_idempotent`；`test_feedback_rejects_foreign_or_user_message`（404）；`test_feedback_up_not_pooled`；`test_snapshot_for_message_finds_turn`（runner 层，两轮对话取第一轮）。
- [ ] **Step 2–4:** FAIL → 实现 → `uv run pytest -q` 全绿。
- [ ] **Step 5:** 提交 `feat(ch09): thumbs-down feedback endpoint pools the turn's question`；dev-notes。

### Task 8: 飞轮：候选粗筛 + 一次调用的标准化查重（接线，TDD）

**Files:**
- Create: `app/flywheel/__init__.py`, `app/flywheel/candidates.py`, `app/flywheel/normalizer.py`, `app/prompts/flywheel.py`
- Modify: `app/core/config.py`（`flywheel_timeout_seconds: float = 20`、`flywheel_candidates: int = 5`）
- Test: `tests/flywheel/test_candidates.py`, `tests/flywheel/test_normalizer.py`

**Interfaces:**
- Consumes: `app.knowledge.embedder.Embedder`（BGE-M3，测试用 `tests/knowledge/fakes.FakeEmbedder`）。
- Produces:
  - `@dataclass(frozen=True) class Candidate: id: int; question: str; status: str`。
  - `class CandidateFinder: __init__(self, embedder: Embedder, top_k: int)`; `async def find(self, text: str, rows: Sequence[Candidate]) -> list[Candidate]`：余弦相似度降序取 top_k；进程内缓存 `question → 向量`（以问题文本为键，行改问法即失效）；向量计算走 `asyncio.to_thread`。
  - `class NormalizeResult(BaseModel): normalized_question: str; suggested_answer: str; matched_question_id: int | None`。
  - `Normalizer = Callable[[str, list[Candidate]], Awaitable[NormalizeResult]]`；`build_normalizer(model, method: str, *, timeout: float) -> Normalizer`：结构化输出；`matched_question_id` 不在候选 id 里 → 置 None；超时 / 异常 → 向上抛 `NormalizeError`（调用方决定留空待补跑，不 fail open）。
  - `FLYWHEEL_PROMPT`（`app/prompts/flywheel.py`）：英文；要求标准化成英文 FAQ 式问句、保留原意、去情绪；对照编号候选判同义（同一个意思才返回 id，近而不同返回 null）；示例答案不知道就写 `(needs human answer)`，不编政策数字、天数、金额。
- [ ] **Step 1:** 失败测试：`test_find_orders_by_similarity`；`test_find_caches_vectors`（同问题第二次不再调 embedder）；`test_normalizer_drops_unknown_match`（fake model 返回 id 99、候选只有 1 → None）；`test_normalizer_timeout_raises`。
- [ ] **Step 2–4:** FAIL → 实现 → 全绿。
- [ ] **Step 5:** 提交 `feat(ch09): flywheel candidate prefilter and one-call normalize+dedup`；dev-notes。

### Task 9: 飞轮 Prompt 用标注样例验证（Prompt 任务，评估代替 TDD）

**Files:**
- Create: `evals/flywheel_cases.jsonl`, `evals/run_flywheel_eval.py`
- Modify: `Makefile`（`eval-flywheel`）, 视结果改 `app/prompts/flywheel.py`

**Interfaces:**
- Consumes: Task 8 `build_normalizer`；ch04 裁判模型构造（`evals.run_rag_eval.judge_model_name` 同款读取 `JUDGE_MODEL`）。
- Produces: 样例格式 `{"id","raw","candidates":[{"id","question","status"}],"expect_match": int|null,"must_keep":[关键词],"note"}`。

- [ ] **Step 1:** 标 ~30 条：口语 / 带情绪 / 中英混杂 / 一句多问各若干；带候选的同义（应命中）、近而不同（「How long does a refund take?」vs「What is the return window?」应 null）、无候选；至少 3 条原话诱导编数字。
- [ ] **Step 2:** 实现评估：查重准确率（`matched_question_id == expect_match`）；改写检查（规则：成问句以 `?` 结尾、`must_keep` 关键词全在；裁判：保义 yes/no）；编造检查（示例答案出现原话与候选都没有的数字 → 计为编造）。报告 `evals/reports/flywheel-<ts>.md`。
- [ ] **Step 3:** 跑 `make eval-flywheel`。通过线：查重准确率 ≥ 90%、保义 ≥ 90%、编造 0 条。不达标改 Prompt 重跑，每轮数字记 dev-notes。
- [ ] **Step 4:** 提交 `feat(ch09): flywheel prompt eval with labelled cases`；dev-notes 记最终分数与改过几轮。

### Task 10: 飞轮服务：处理、复发回退、后台触发、补跑

**Files:**
- Create: `app/flywheel/service.py`, `app/repositories/review.py`, `app/flywheel/cli.py`
- Modify: `app/graph/nodes.py`（log_turn 触发）, `app/api/routes/feedback.py`（触发）, `app/api/deps.py`（`get_flywheel`）, `app/main.py`（lifespan 关闭时等待 / 取消任务）, `Makefile`（`flywheel-backfill`）
- Test: `tests/flywheel/test_service.py`, `tests/repositories/test_review.py`

**Interfaces:**
- Consumes: Task 1 模型、`TurnIds.pool`；Task 8 `CandidateFinder`、`Normalizer`。
- Produces:
  - `ReviewRepository(session_factory)`：`all_candidates() -> list[Candidate]`；`pool_row(id) -> LowConfidenceQuestion | None`；`unmatched_pool_ids() -> list[int]`；`apply_match(pool_id, result: NormalizeResult) -> int`（单事务：未命中建行；命中 `待审` 计数+1；命中 `驳回` 计数+1 状态不变；命中 `通过` 计数+1 并退回 `待审`、保留 `approved_answer`；最后回写 `matched_review_id`；返回 review id）；`list_queue(status: str | None) -> list[dict]`（含 `recurring = review_status=="待审" and approved_answer is not None`，按 `occurrence_count` 降序）；`detail(review_id) -> dict | None`（行 + 归并的池子行）；`set_status(review_id, expect: str, new: str, approved_answer: str | None) -> bool`（条件更新，`expect` 不符返回 False）；`add_eval_run(dataset_size, metrics) -> int`（`triggered_by="手动"`）；`eval_runs() -> list[dict]`。
  - `class Flywheel: __init__(self, repo, finder, normalizer)`；`async def process(self, pool_id: int) -> int | None`（`matched_review_id` 已有 → 跳过返回 None；整个过程持一把 `asyncio.Lock`）；`def schedule(self, pool_ids: Iterable[int]) -> None`（每个 id 一个 task，引用存 `self._tasks`，完成即移除，异常 `logger.warning("flywheel failed pool=%s", id)`）；`async def backfill(self) -> int`；`async def shutdown(self) -> None`。
  - `make_log_turn(messages, flywheel: Flywheel | None)`：写完后 `flywheel.schedule(ids.pool)`；`GraphDeps` + `flywheel`。
- [ ] **Step 1:** 失败测试：`test_process_creates_new_gap`；`test_process_merges_pending`（计数 2、两条池子行指向同一行）；`test_process_rejected_stays_rejected`；`test_process_recurrence_reopens_approved`（状态 `待审`、`approved_answer` 保留、`list_queue` 里 `recurring` True）；`test_process_ignores_match_outside_candidates`（Review Focus 2）；`test_process_failure_leaves_row_unmatched`（normalizer 抛错 → `matched_review_id` 仍 NULL、review_queue 无新行）；`test_concurrent_same_question_merges`（Review Focus 3：`asyncio.gather` 两个 process，fake normalizer 第二次返回第一次建的 id → 一行计数 2）；`test_backfill_processes_unmatched`；`test_log_turn_schedules_pool_ids`（图测试：weak 轮后 flywheel 替身收到 id）。
- [ ] **Step 2–4:** FAIL → 实现 → `uv run pytest -q` 全绿。
- [ ] **Step 5:** 提交 `feat(ch09): flywheel service with recurrence reopen, background trigger, backfill`；dev-notes。

### Task 11: 审核接口：列表、详情、通过（ch03 落库）、驳回

**Files:**
- Create: `app/api/routes/review.py`
- Modify: `app/main.py`（挂路由；`/review` 静态页留给 Task 15）, `app/schemas/`（review 请求体）
- Test: `tests/api/test_review.py`

**Interfaces:**
- Consumes: Task 10 `ReviewRepository`；`KnowledgeService.add_manual(text, content_type, vectorize=False)` 与 `app/api/routes/kb.py` 的 `_vectorize_after` 同款逻辑（抽成 `kb.vectorize_after(service)` 公共函数复用，不复制）；Task 12 `EvalScheduler.request_retrieval_run()`（本任务以可选依赖注入，`None` 跳过）。
- Produces:
  - `GET /api/review/queue?status=待审|通过|驳回`（省略 = 全部）→ list。
  - `GET /api/review/queue/{id}` → 详情（含 `originals: [{id, raw_question, source, reason, created_at, retrieved_chunks}]`、`recurring`），不存在 404。
  - `POST /api/review/queue/{id}/approve {approved_answer: str 1..2000 stripped}` → 拼 ch03 manual FAQ 文本 `"# Flywheel answers\n\n## {normalized_question}\n\n{approved_answer}\n"`，`add_manual(text, "faq", vectorize=False)`，再 `vectorize_after`；成功写库后 `set_status(id, "待审", "通过", answer)`，False → 409；响应 `{"status":"通过","inserted","duplicates","vectorized": bool,"note"}`；向量化成功才 `request_retrieval_run()`。`add_manual` 抛 MySQL 错误 → 503，状态不改。
  - `POST /api/review/queue/{id}/reject` → `set_status(id, "待审", "驳回", None)`，False → 409。
  - 先检查状态再写库：非 `待审` 直接 409（防重复写库）。
- [ ] **Step 1:** 失败测试：`test_queue_lists_by_occurrence`；`test_detail_includes_originals_and_snapshots`；`test_approve_writes_kb_and_marks_approved`（fake KnowledgeService 收到的文本含问题与答案、状态 `通过`、eval scheduler 被调用一次）；`test_approve_twice_conflicts`（Review Focus 4，第二次 409、`add_manual` 只调一次）；`test_approve_vectorize_failure_keeps_approval`（Review Focus 5，`vectorized` False、状态 `通过`、scheduler 未调用）；`test_reject_then_approve_conflicts`。
- [ ] **Step 2–4:** FAIL → 实现 → 全绿。
- [ ] **Step 5:** 提交 `feat(ch09): review queue API, approval goes through the ch03 ingest path`；dev-notes。

### Task 12: 评估流水线：检索段 + 线上知识段生成、落表、趋势

**Files:**
- Create: `evals/run_eval_pipeline.py`, `evals/eval_trend.py`, `app/flywheel/eval_scheduler.py`
- Modify: `Makefile`（`eval-run`、`eval-trend`）, `app/api/routes/review.py`（`GET /api/review/eval-runs`）, `app/api/deps.py`, `app/main.py`
- Test: `tests/evals/test_eval_pipeline.py`, `tests/evals/test_eval_trend.py`, `tests/flywheel/test_eval_scheduler.py`

**Interfaces:**
- Consumes: `evals.rag_metrics.case_retrieval`、`aggregate`、`generation_metrics` 的拒答口径；`evals.run_rag_eval.build_real_judge`、`load_cases`、`with_retry`；Task 2 policy；Task 5 `build_agent_graph`（含 self_checker）；Task 10 `ReviewRepository.add_eval_run`。
- Produces:
  - `async def run_pipeline(deps: EvalDeps, *, retrieval_only: bool, limit: int | None = None) -> EvalOutcome`；`EvalOutcome(dataset_size: int, metrics: dict)`；`metrics` 键：`recall_at_5, recall_at_10, mrr, faithfulness (None when retrieval_only), refusal_rate (None when retrieval_only), strategy="hybrid_rerank", retrieval_only, git_sha, kb_chunks`。
  - 检索段：每题整句 `pipeline.run(query)`，用 `case_retrieval([items], expects)`。
  - 生成段：每题 `pipeline.run` → `is_sufficient`；不足计拒答；足够则构造最小 `TurnState`（`turn_input(0, "eval", query)` + `resolved_message=query`、`route="knowledge"`、`citations`、`standard_question`、`retrieval_snapshot`），在 `langgraph` stream writer 空实现下 `await agent.ainvoke(state)`，取最终 AIMessage；`self_check_refused` → 拒答；否则交裁判判 faithful。不经 checkpointer、不写 MySQL、不落池。
  - CLI：`python -m evals.run_eval_pipeline [--retrieval-only] [--limit N] [--trigger 手动]` → 落 `eval_runs` 一行，打印 metrics；报告 `evals/reports/eval-run-<ts>.md`。
  - `trend_rows(runs: list[dict]) -> list[dict]`：每行每指标与**同类轮次**（`retrieval_only` 相同）上一轮比，差 ≤ −0.01 标 `▼`、≥ +0.01 标 `▲`，`None` 显示 `—`；`python -m evals.eval_trend` 打印表格。
  - `class EvalScheduler: request_retrieval_run() -> None`（单飞：进行中再请求则跑完后补跑一次）；`shutdown()`。
  - `GET /api/review/eval-runs` → 按 `created_at` 升序的轮次列表。
- [ ] **Step 1:** 失败测试：`test_trend_marks_drop_against_same_kind`（全量、检索、全量三轮 → 第三轮与第一轮比）；`test_trend_none_faithfulness_dash`；`test_retrieval_only_pipeline_metrics`（fake pipeline + 2 条 case → recall/mrr 数值、faithfulness None）；`test_generation_refusal_not_in_faithfulness_denominator`（一题闸拦、一题自评拒、一题回答 → faithfulness 分母 1、refusal_rate 2/3）；`test_scheduler_coalesces`（连请 3 次 → 实际跑 2 次）。
- [ ] **Step 2–4:** FAIL → 实现 → 全绿。
- [ ] **Step 5:** 真实跑一轮全量：`make eval-run`（需 MySQL、Milvus、GPU、API）；`make eval-trend` 能看到这一轮；分数与 ch04 报告同量级（若 Recall 明显低于 ch04 hybrid_rerank，先查是否 E 桶整句口径所致，写进 dev-notes）。
- [ ] **Step 6:** 提交 `feat(ch09): eval pipeline over the live knowledge segment, eval_runs trend`；dev-notes 记首轮分数。

### Task 13: Langfuse 自部署与链路接入

**Files:**
- Create: `docker-compose.langfuse.yml`, `app/observability/__init__.py`, `app/observability/langfuse.py`
- Modify: `pyproject.toml`（`langfuse`）, `app/core/config.py`, `.env.example`, `app/graph/builder.py`, `app/graph/runner.py`, `app/graph/nodes.py`（log_turn 返回 trace 需要的字段已在 state，无需改则跳过）, `app/api/routes/feedback.py`（👎 打分）, `app/main.py`（shutdown flush）, `Makefile`（`lf-up`、`lf-down`）
- Test: `tests/observability/test_langfuse.py`, `tests/graph/test_runner.py`

**Interfaces:**
- Consumes: Context7 查到的 Langfuse v4 API（`get_client`、`langfuse.langchain.CallbackHandler`、`start_as_current_observation`、`propagate_attributes`、`get_current_trace_id`、`create_score`、`shutdown`）——实现前再查一次并把用到的签名记进 dev-notes。
- Produces:
  - Settings：`langfuse_enabled: bool = False`、`langfuse_public_key: str = ""`、`langfuse_secret_key: str = ""`、`langfuse_base_url: str = "http://127.0.0.1:3100"`；key 空则视为关闭。
  - `class Tracing`（`app/observability/langfuse.py`）：`enabled: bool`；`callbacks() -> list`（关闭 → `[]`）；`@contextmanager turn(conversation_id: int, user_id: str) -> Iterator[TurnSpan]`（关闭 → 空实现）；`TurnSpan.finish(metadata: dict, intent: str | None) -> str | None`（写根 span metadata + tag `intent:<intent>`，返回 trace id）；`score_feedback(trace_id: str, value: int) -> None`；`shutdown()`。所有方法内部 try/except → `logger.warning("langfuse …")`，绝不抛出。
  - `build_graph(deps, checkpointer, callbacks: list | None = None)`：`compile(...)` 后有 callbacks 则 `.with_config(callbacks=callbacks)`（Context7 确认 `with_config` 与 checkpointer、`astream(config)` 的合并语义；冲突则停下来问用户）。
  - runner `_run` 包在 `tracing.turn(...)` 里，结束时 `finish({"intent","route","gate","evidence_confidence","stop_reason","agent_tokens"}, intent)`，trace id 写回 checkpoint 状态 `turn_trace_id`（`aupdate_state` as_node `log_turn`）；`TurnState` + `turn_trace_id: str | None`。
  - 👎 时 runner 新方法 `trace_for_message(conversation_id, message_id) -> str | None`（同 `snapshot_for_message` 的遍历），有则 `score_feedback(trace_id, 0)`，name `user_feedback`。
  - `docker-compose.langfuse.yml`：langfuse-web（宿主 3100）、langfuse-worker、postgres、clickhouse、redis、minio（各自卷，宿主端口只绑 127.0.0.1 且不占 3307/19531/9092/9000），`LANGFUSE_INIT_*` 预建组织、项目、key（取自 `.env`，`.env.example` 只放占位）。
- [ ] **Step 1:** 失败测试：`test_tracing_disabled_is_noop`（无 key → callbacks 空、turn/finish 不抛）；`test_tracing_swallows_client_errors`（client 方法抛错 → 只 WARNING）；`test_runner_finishes_span_with_intent`（假 Tracing 记录到 `intent`）；`test_graph_with_callbacks_invokes_handler`（假 callback handler 收到 `on_chain_start`）。
- [ ] **Step 2–4:** FAIL → 实现 → `uv run pytest -q` 全绿。
- [ ] **Step 5:** 真实验证：`make lf-up`，浏览器开 `http://localhost:3100` 登录预建用户；`.env` 开启后 `make dev`，发知识类、退款类、业务类各一条；Langfuse 里点开 trace，能看到 `prepare_context → … → log_turn` 节点树、LLM generation 的 prompt 与 token、`retrieve` 输出里的快照、根 span metadata 有 `intent`。截图存 `dev-notes/ch09-assets/langfuse-trace.png`。
- [ ] **Step 6:** 关掉 Langfuse 容器再发一条：聊天正常，日志一条 WARNING。
- [ ] **Step 7:** 提交 `feat(ch09): self-hosted Langfuse, graph callbacks at compile, per-turn root span`；dev-notes。

### Task 14: 按意图 token 汇总

**Files:**
- Create: `scripts/lf_token_by_intent.py`
- Modify: `Makefile`（`lf-tokens`）
- Test: `tests/observability/test_token_by_intent.py`

**Interfaces:**
- Consumes: Langfuse Metrics API v2（`view: observations`，按 `traceId` 维度 top-N，度量 `inputTokens`/`outputTokens`/`totalTokens` 求和——字段名以 Context7 / 自部署 API 参考为准）与 Observations API v2（取根 span `chat_turn` 的 `metadata.intent`）；走 SDK `api.metrics` / `api.observations`。
- Produces: `aggregate_by_intent(trace_tokens: dict[str, dict], trace_intent: dict[str, str]) -> list[dict]`（键 `intent, traces, input, output, total, avg_per_turn, share`，按 `total` 降序；无意图的 trace 归 `unknown`）；CLI `--days N` 打印表格并写 `evals/reports/tokens-by-intent-<ts>.md`。
- [ ] **Step 1:** 失败测试：`test_aggregate_by_intent_sorts_and_shares`；`test_unknown_intent_bucket`。FAIL → 实现 → PASS。
- [ ] **Step 2:** 真实验证：先发 ≥ 10 条覆盖 ≥ 4 种意图的对话（复用 `scripts/payloads/` 已有载荷），`make lf-tokens` 输出表格，最烧钱意图排第一。Metrics API 字段走不通 → 停下来问用户。
- [ ] **Step 3:** 提交 `feat(ch09): token spend by intent from Langfuse metrics`；dev-notes 记表格。

### Task 15: 前端（Vibe Coding，不走 TDD / review）

**Files:**
- Modify: `app/web/index.html`, `app/main.py`（`/review` 返回 `app/web/review.html`）
- Create: `app/web/review.html`

**Interfaces:**
- Consumes: Task 6 `done.message_id`、历史消息 `id`；Task 7 feedback 接口；Task 11 审核接口；Task 12 `GET /api/review/eval-runs`。
- [ ] **Step 1:** 聊天页：👎 / 👍 调 `POST /api/conversations/{id}/feedback`（消息 id 来自 done 事件或历史接口）；失败恢复可点并提示重试。
- [ ] **Step 2:** 审核页初版：待审列表（标准化问题、出现次数、示例答案、复发标记），通过（弹出预填示例答案的可编辑框）/ 驳回；行可展开看归并原话与每条的召回片段（rank、分数、问题、答案）；三道审核闸提示；第二标签 `eval_runs` 趋势（折线 + 表格，▼ 高亮）。
- [ ] **Step 3:** 用浏览器面板验证（preview 工具）：点 👎 后待审页出现该问题；审核页展开看到快照；截图存 `dev-notes/ch09-assets/`。
- [ ] **Step 4:** 交给用户，按用户描述迭代；每轮用户原话与改动记 dev-notes。
- [ ] **Step 5:** 提交 `feat(ch09): review console and thumbs-down wiring (vibe coding)`。

### Task 16: 端到端演示与验收

**Files:**
- Create: `scripts/demo_ch09.ps1`, `dev-notes/ch09-demo-output.txt`
- Modify: `Makefile`（`demo-ch09`）, `README.md`（ch09 一段：起 Langfuse、迁移、演示命令）

- [ ] **Step 1:** 演示脚本按验收顺序：①发一条知识库没有的知识类问题 → 拿到兜底话术；②轮询 `/api/review/queue` 直到出现该问题，打印详情里的原话与快照；③调 approve；④等检索段评估落表；⑤同一问题再问 → 回答含核准答案要点；⑥对另一条回答发 👎 → 出现在待审队列；⑦`make lf-tokens`；⑧`make eval-trend`（≥ 2 轮：Task 12 的全量 + ③ 触发的检索段）。
- [ ] **Step 2:** 跑 `make demo-ch09`，输出存 `dev-notes/ch09-demo-output.txt`；验收 1 用 Task 13 的 Langfuse 截图。
- [ ] **Step 3:** `uv run pytest -q` 全绿，记测试数。
- [ ] **Step 4:** 提交 `docs(ch09): end-to-end demo and acceptance`；dev-notes 补「完结交付」：演示命令、测试结果、dev-notes 路径。
