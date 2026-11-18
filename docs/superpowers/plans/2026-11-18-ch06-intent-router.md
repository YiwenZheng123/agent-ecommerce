# Ch06 意图识别与指代消解（分流器正式版）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 ch05 占位的指代消解 / 意图识别 / 分流做成正式版，并新增退款退货 / 售后的确定性子流程（订单选择器用 LangGraph `interrupt()` 暂停续跑）。

**Architecture:** 主图 `resolve_reference(LLM) → classify_intent(LLM, 9 类 + confidence) → route → route_by_intent` 分到 5 个出口；`refund_flow` 出口是一串确定性节点 `extract_order → [pick_order(interrupt)] → fetch_order → expand_query → retrieve_multi → confidence_gate → agent(退款模式) → refund_options`。Runner 增加「续跑」入口和 `order_picker` 事件；退款工单复用 `tickets`。

**Tech Stack:** Python 3.12、LangGraph（`interrupt` / `Command`）、langchain-openai、FastAPI SSE、SQLAlchemy async、pytest-asyncio、现有 Milvus / bge reranker 检索管道。

**Spec:** `docs/superpowers/specs/2026-11-18-ch06-intent-router-design.md`（每个任务的实现者都要读对应章节）

## Global Constraints

- 技术选型定死；发现矛盾或走不通**停下来问用户**，不自行换方案。
- 动手写任何 LangGraph / LangChain / FastAPI / SQLAlchemy 调用前，先用 Context7 查当前文档（库 ID：LangGraph `/websites/langchain_oss_python_langgraph`）。已核对：`Command(resume=x)` 的 `x` 是 `interrupt()` 返回值；续跑时被中断节点**从头重跑**；普通 dict 输入在已有 thread 上 = 从入口开新一轮。
- 9 类意图值固定：`logistics, order, product_inquiry, refund_return, after_sales, complaint, human, chitchat, other`。
- 5 个出口值固定：`knowledge, refund_flow, business, fallback_script, escalate`；映射表只存在 `app/graph/state.py:ROUTE_OF`。
- 所有话术、Agent 回复英文；不在日志里打印用户原文、订单内容、工具结果。
- ch02 工具（`query_order` / `query_logistics` / `query_product` / `create_ticket`）签名与行为不改。
- 只有 `log_turn` 写持久历史 `messages` 和 MySQL；中断 / 失败的轮次不留历史。
- 选项集合 ⊆ `["refund", "human", "ticket"]`，按此顺序；只对产生它的那一轮有效。
- 配置默认值：`RESOLVE_TIMEOUT_SECONDS=8`、`RESOLVE_HISTORY_TURNS=3`、`INTENT_MIN_CONFIDENCE=0.6`、`INTENT_CASCADE_ENABLED=false`、`INTENT_SMALL_MODEL=`（空）、`INTENT_ESCALATE_CONFIDENCE=0.8`、`EXPAND_TIMEOUT_SECONDS=8`、`EXPAND_QUERY_COUNT=3`。
- 订单号正则：`(?<!\d)\d{4,12}(?!\d)`。
- 退款原因枚举：`changed_mind`「Changed my mind」、`defective`「Defective or damaged」、`wrong_item`「Wrong item or not as described」、`missing_parts`「Missing parts」、`late_delivery`「Arrived too late」、`other`「Other」。
- 产出不是可单测代码的任务（Task 9、10）用评估集代替 TDD；**前端不在本计划内**（Vibe Coding，后端完成后与用户逐步做）。
- 测试命令：`uv run pytest`（Windows 上 `python` 是商店别名，一律用 `uv run`）。
- 每个任务完成后在 `dev-notes/ch06.md` 追加一段（用户原话 / 产出 / 纠偏 / 翻车四样），与代码同一提交或紧随其后。

## Review Focus

1. **续跑与新消息竞争**：用户点卡片的同时又发了新消息 → 两者在会话锁里串行；后到的续跑若中断已被新消息作废，返回 409，不得续跑出半截状态。（Task 7 测试 `test_resume_after_new_message_is_409`）
2. **伪造 / 过期的 order_id**：续跑传别人的订单号或不在卡片列表里的订单号 → 422，图不前进。（Task 7 `test_resume_rejects_order_not_offered`）
3. **重跑节点的副作用**：`pick_order` 续跑时重跑，不能重复发卡片、不能重复查订单。（Task 6 `test_pick_order_rerun_emits_nothing`）
4. **消解把历史里别的订单号带进来**：历史里出现过 1003 和 1005，用户问「第二个能退吗」——消解结果由模型给，`extract_order` 只信消解句；若消解句里有两个订单号取第一个，且 `fetch_order` 照常做归属校验。（Task 6 `test_extract_order_takes_first_and_ownership_still_checked`）
5. **退款按钮重复点 / 跨轮点**：提交退款后再点同一按钮，或下一轮才点 → 409；同订单已有待处理退款单 → existing。（Task 8 `test_refund_ticket_twice_is_409_then_existing_on_new_offer`）

---

### Task 1: 数据层——tickets 加列、退款去重、订单列表

**Files:**
- Modify: `app/db/models.py`（`Ticket` 加 `order_id: Mapped[str | None] = mapped_column(String(12), nullable=True)`、`refund_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)`）
- Create: `db/init/05_ch06_tickets.sql`
- Modify: `app/repositories/tickets.py`、`app/tools/mock_data.py`、`Makefile`（`db-migrate-ch06`）
- Create: `app/graph/orders.py`（订单摘要）
- Test: `tests/db/test_models.py`、`tests/repositories/test_tickets_refund.py`（新目录如无则建，含 `__init__.py`）、`tests/tools/test_list_orders.py`

**Interfaces:**
- Produces:
  - `TicketRecord` 增加 `order_id: str | None`、`refund_reason: str | None`
  - `TicketRepository.create(conversation_id, description, ticket_type, *, today=None, order_id: str | None = None, refund_reason: str | None = None) -> TicketRecord`
  - `TicketRepository.find_pending(conversation_id, ticket_type)`：**排除 `refund_reason IS NOT NULL` 的行**
  - `TicketRepository.find_pending_refund(conversation_id: int, order_id: str) -> TicketRecord | None`
  - `mock_data.list_orders_for(user_id: str) -> list[MockOrder]`（`owns_order` 过滤，`created_at` 倒序）
  - `app/graph/orders.py`: `order_summary(order: MockOrder) -> dict`（键 `order_id, status, created_at(iso), total_amount, items=[{name, quantity}]`，无手机号）；`picker_orders(user_id: str, limit: int = 10) -> list[dict]`

- [ ] **Step 1: 写失败测试**
  - `test_refund_ticket_persists_order_and_reason`：`create(..., TicketType.after_sales, order_id="1003", refund_reason="defective")` 后 `find_pending_refund(cid, "1003")` 返回该记录且两字段正确。
  - `test_find_pending_ignores_refund_tickets`：只有一张退款售后单时 `find_pending(cid, after_sales)` 为 `None`。
  - `test_find_pending_refund_is_per_order`：1003 的退款单不影响 `find_pending_refund(cid, "1005")`。
  - `test_list_orders_for_customer_a`：`list_orders_for("customer-a")` 含 1001–1010 和奇数 1011–1019，不含偶数 1012；按 `created_at` 倒序。
  - `test_list_orders_blank_user_is_empty`：`list_orders_for("  ") == []`。
  - `test_order_summary_has_no_phone`：`"phone" not in order_summary(get_order("1003"))`；`picker_orders("u1")` 长度 ≤ 10。
- [ ] **Step 2:** `uv run pytest tests/repositories/test_tickets_refund.py tests/tools/test_list_orders.py -v` → FAIL（属性 / 函数不存在）
- [ ] **Step 3: 实现** 上面的接口；`05_ch06_tickets.sql` 用存储过程或 `information_schema` 判断后 `ALTER TABLE tickets ADD COLUMN order_id VARCHAR(12) NULL, ADD COLUMN refund_reason VARCHAR(32) NULL`，重复执行不报错；`make db-migrate-ch06` 用 `docker compose exec -T mysql mysql ... < db/init/05_ch06_tickets.sql`（照 `db-reset` / `kb-init-db` 的连接参数）。
- [ ] **Step 4:** `uv run pytest` → 全绿（ch02 / ch05 的工单测试不受影响）
- [ ] **Step 5:** `make db-migrate-ch06` 对运行中的 MySQL 执行两次，第二次无报错；`DESCRIBE tickets` 可见两列。
- [ ] **Step 6: 提交** `feat(ch06): tickets refund columns, refund dedupe and order list`

### Task 2: 多查询检索 `run_many` 与 Query 扩写器

**Files:**
- Modify: `app/knowledge/pipeline.py`、`app/knowledge/query.py`、`app/core/config.py`
- Create: `app/prompts/expand.py`
- Test: `tests/knowledge/test_run_many.py`、`tests/knowledge/test_expander.py`（沿用现有 knowledge 测试的 fake store / reranker 写法，看 `tests/knowledge/` 里已有的 pipeline 测试）

**Interfaces:**
- Produces:
  - `PipelineResult` 新增字段 `queries: tuple[str, ...] = ()`（放最后，带默认值，不破坏现有构造）
  - `RetrievalPipeline.run_many(standard_question: str, queries: list[str], *, product_category: str | None = None, strategy: Strategy = "hybrid_rerank") -> PipelineResult`
  - `Expander = Callable[[str, list[str]], Awaitable[list[str]]]`；`build_expander(model, method, *, timeout: float, count: int) -> Expander`，调用 `expand(standard_question, entity_hints)`；失败返回 `[]`
  - `class ExpandResult(BaseModel): queries: list[str]`
  - Settings：`expand_timeout_seconds: float = 8`、`expand_query_count: int = 3`

- [ ] **Step 1: 写失败测试**
  - `test_run_many_dedupes_and_reranks_once`：fake store 对 3 条查询返回重叠的 chunk id `[1,2] [2,3] [3,4]`；断言 reranker 只被调用 1 次、query 参数是 `standard_question`、passages 恰好 4 条（1,2,3,4）、`result.queries == (standard, q1, q2)`。
  - `test_run_many_gate_matches_run`：同一 fake 下 top rerank 0.04 → `status == "low_confidence"`；0.06 → `"sufficient"`（阈值 0.05）。
  - `test_run_many_empty_collection_raises`：所有路无命中且 `count()==0` → `KnowledgeEmptyError`。
  - `test_run_many_never_rewrites`：fake rewriter 被调用次数为 0。
  - `test_expander_returns_count_queries`：fake 结构化模型返回 5 条 → 截成 3 条、去掉空白和与标准问法相同的项。
  - `test_expander_failure_returns_empty`：模型抛异常 / 超时 / 返回 0 条 → `[]`，日志不含问句原文。
- [ ] **Step 2:** 运行上述测试 → FAIL
- [ ] **Step 3: 实现** `run_many`：对 `[standard, *queries]` 并发 `asyncio.to_thread(self._hybrid, q, self._synonyms.expand(q), expr, fusion_top_k)`（strategy 非 hybrid_rerank 时按对应路），合并按 chunk id 取最高召回分，后续 `_done_rows → _rerank(standard, ...) → top_k → 闸门` 与 `run()` 共用一个私有函数（把 `run()` 尾部抽出来，`run()` 行为不变）。`EXPAND_PROMPT` 按 spec §7.1 写规则（侧重点不同、实体一致、不编型号参数、英文、每条一句），输入变量 `question`、`entities`。
- [ ] **Step 4:** `uv run pytest` → 全绿
- [ ] **Step 5: 提交** `feat(ch06): multi-query retrieval and query expander`

### Task 3: 指代消解 + 改写节点

**Files:**
- Create: `app/graph/resolve.py`、`app/prompts/resolve.py`
- Modify: `app/graph/state.py`、`app/graph/nodes.py`（`resolve_reference` 改成工厂、`retrieve` 的 rewrite 开关）、`app/graph/builder.py`（`GraphDeps` 加 `resolver: Resolver`、`history_turns: int`）、`app/api/deps.py`（接线 `build_resolver(get_chat_model(settings, temperature=0), ...)`）、`app/core/config.py`
- Test: `tests/graph/test_resolve.py`

**Interfaces:**
- Produces:
  - `history_window(messages: list[AnyMessage], turns: int) -> list[dict]`：返回 `[{"role": "user"|"assistant", "text": str}]`，只含 HumanMessage 和**无 tool_calls 的** AIMessage，去引用角标（复用 `neutralize_history` 或其正则），每条截断 500 字，取最近 `turns` 轮（一轮 = 一条 user + 其后最终 assistant）
  - `format_history(window: list[dict]) -> str`（`Customer: ... / Assistant: ...` 每行一条；空窗口返回 `"(no earlier messages)"`）
  - `Resolver = Callable[[str, list[dict]], Awaitable[tuple[str, str | None]]]`；`build_resolver(model, method, *, timeout) -> Resolver`，返回 `(resolved, error_type_name_or_None)`；失败 / 空 / >300 字 → `(原话, "<ExcName>"|"empty"|"too_long")`
  - `make_resolve_reference(resolver: Resolver, history_turns: int) -> Node`：写 `resolved_message`、`resolve_error`、`history_window`，并保留 ch05 的 `messages` 初始化
  - `TurnState` 新增：`intent_confidence: float | None`、`intent_error: str | None`、`resolve_error: str | None`、`history_window: list[dict]`、`order_id: str | None`、`order: dict | None`、`order_lookup: str | None`、`queries: list[str]`、`refund_verdict: dict | None`、`refund_draft: dict | None`；**删除** `prev_ai_message`；`turn_input(conversation_id, user_id, user_message)` 去掉第 4 参数并给新字段默认值（`history_window=[]`、`queries=[]`、其余 `None`）
  - `make_retrieve`：调用 `pipeline.run(resolved, rewrite=state["resolve_error"] is not None)`
  - Settings：`resolve_timeout_seconds: float = 8`、`resolve_history_turns: int = 3`

- [ ] **Step 1: 写失败测试**
  - `test_history_window_skips_tool_messages_and_strips_markers`：历史 `[Human("order 1003?"), AI(tool_calls=[...]), Tool(...), AI("It has a Smart Watch S2 [1].")]` → `[{"role":"user","text":"order 1003?"},{"role":"assistant","text":"It has a Smart Watch S2."}]`（角标去掉后的确切文本以 `neutralize_history` 输出为准）。
  - `test_history_window_keeps_last_n_turns`：5 轮历史、`turns=3` → 6 条，从第 3 轮开始。
  - `test_resolver_success`：fake 结构化模型返回 `{"standard_question": "Can the Smart Watch S2 from order 1003 be returned?"}` → `(该句, None)`。
  - `test_resolver_failure_falls_back`：抛 `TimeoutError` → `("这个能退吗", "TimeoutError")`；返回 301 字 → `(..., "too_long")`。
  - `test_retrieve_skips_rewrite_after_resolve`：fake pipeline 记录 `rewrite` 参数——`resolve_error=None` 时 `False`，否则 `True`。
  - `test_resolve_node_passes_history_window`：fake resolver 收到的窗口等于 `history_window(state["messages"], 3)`。
- [ ] **Step 2:** 运行 → FAIL
- [ ] **Step 3: 实现**；`RESOLVE_PROMPT` 按 spec §5 规则写（补全代词到历史里出现过的实体、找不到所指保留原话不猜、已完整就原样、吸收 ch04 `REWRITE_PROMPT` 的规范化规则、英文、不作答），输入变量 `history`、`message`。修 ch05 测试里所有 `turn_input(..., prev_ai_message)` 与 `fixed_classifier` 签名的调用（下一任务会再改分类器，本任务只删 `prev_ai_message` 并让旧分类器以 `(resolved_message, "")` 调用，保持绿）。
- [ ] **Step 4:** `uv run pytest` → 全绿
- [ ] **Step 5: 提交** `feat(ch06): LLM coreference resolution and rewrite node`

### Task 4: 意图识别正式版 + 5 出口分流

**Files:**
- Modify: `app/graph/state.py`（`INTENTS`、`ROUTE_OF`、删 `UNKNOWN`）、`app/graph/intent.py`（重写）、`app/prompts/intent.py`（重写为四件套初版）、`app/graph/nodes.py`、`app/graph/builder.py`、`app/prompts/scripts.py`、`app/core/llm.py`、`app/core/config.py`、`app/api/deps.py`（分类器新参数；`intent_cascade_enabled` 且 `intent_small_model` 非空时传 `small_model=get_chat_model(settings, temperature=0, model=settings.intent_small_model)`）
- Test: `tests/graph/test_intent.py`（重写）、`tests/graph/test_graph.py`（改）

**Interfaces:**
- Consumes: Task 3 的 `history_window` / `format_history`、`resolved_message`
- Produces:
  - `INTENTS = ("logistics","order","product_inquiry","refund_return","after_sales","complaint","human","chitchat","other")`；`OTHER = "other"`
  - `ROUTE_OF = {"product_inquiry":"knowledge","refund_return":"refund_flow","after_sales":"refund_flow","logistics":"business","order":"business","human":"business","chitchat":"fallback_script","other":"fallback_script","complaint":"escalate"}`
  - `route_by_intent(state: TurnState) -> str`（`return ROUTE_OF[state["intent"]]`，条件边函数；`route` 节点照旧把 `route` 写进 State，值也来自 `ROUTE_OF`）
  - `class IntentResult(BaseModel): intent: str; confidence: float`（`confidence` 用 `Field(ge=0, le=1)`）
  - `@dataclass(frozen=True) class IntentDecision: intent: str; confidence: float; error: str | None; model: str  # "large"|"small"`
  - `Classifier = Callable[[str, str], Awaitable[IntentDecision]]`，调用 `classify(resolved_message, history_text)`
  - `build_classifier(model, method, *, timeout, min_confidence, small_model: BaseChatModel | None = None, escalate_confidence: float = 0.8) -> Classifier`
  - `classify_intent` 节点写 `intent`、`intent_confidence`、`intent_error`
  - 节点 `fallback_script`（按 intent 选 `chitchat_reply(...)` 或 `OTHER_REPLY`，无选项）、`escalate`（= ch05 `complaint_reply`，选项 `["human","ticket"]`、`ticket_type="complaint"`）；删除 `chitchat_reply` / `complaint_reply` 节点名
  - `scripts.OTHER_REPLY`（spec §9 原文）；`HUMAN_OPTIONS_ORDER = ("refund", "human", "ticket")`
  - `get_chat_model(settings, *, temperature=None, stream_usage=False, model: str | None = None)`
  - Settings：`intent_min_confidence=0.6`、`intent_cascade_enabled=False`、`intent_small_model: str | None = None`、`intent_escalate_confidence=0.8`
  - `log_turn` 汇总日志新增 `confidence=%.2f intent_error= resolve_error= intent_model=`
  - **过渡**：本任务里 builder 把 `refund_flow` 出口临时接到 `retrieve`（ch05 的知识路径），Task 6 替换；测试只断言 `route` 值。

- [ ] **Step 1: 写失败测试**
  - `test_route_of_covers_every_intent_once`：`set(ROUTE_OF) == set(INTENTS)`，值域 == 5 个出口。
  - `test_route_by_intent_reads_route_of`（参数化 9 类）：`route_by_intent({"intent": i}) == ROUTE_OF[i]`；跑整图后 `final["route"] == ROUTE_OF[i]`。
  - `test_low_confidence_becomes_other`：模型返回 `("order", 0.4)` → `IntentDecision("other", 0.4, None, "large")`。
  - `test_classifier_error_is_other`：抛异常 → `intent="other"`、`confidence=0.0`、`error="<ExcName>"`；返回枚举外值 → `error="out_of_enum"`。
  - `test_cascade_small_confident_used`：small 返回 `("logistics", 0.9)` → large 未被调用、`model="small"`。
  - `test_cascade_small_unsure_escalates`：small `("logistics", 0.5)`、large `("order", 0.95)` → `intent="order"`、`model="large"`。
  - `test_cascade_small_failure_uses_large`：small 抛异常 → large 结果。
  - `test_fallback_script_other_no_model_call`：intent=other → 回复 == `OTHER_REPLY`、无 options 事件、Agent 模型调用 0 次。
  - `test_escalate_offers_human_and_ticket`（改自 ch05 投诉测试）。
  - 改 ch05 `test_routes_each_intent` 为新出口；ch05 `unknown → business` 的测试删除并由 `test_classifier_error_is_other` 替代。
- [ ] **Step 2:** 运行 → FAIL
- [ ] **Step 3: 实现**；`INTENT_PROMPT` 按 spec §4.3 四件套写初版（9 类选择题 + 每类定义 / 边界，沿用 ch05 已校准的边界句；JSON 两字段；≥8 条 few-shot；「其他」兜底说明），输入变量 `history`、`message`。级联逻辑按 spec §4.4。
- [ ] **Step 4:** `uv run pytest` → 全绿
- [ ] **Step 5: 提交** `feat(ch06): 9-intent classifier with confidence and 5-exit routing`

### Task 5: Agent 退款模式——`record_refund_verdict` 与系统消息

**Files:**
- Modify: `app/graph/agent.py`、`app/prompts/agent.py`
- Test: `tests/graph/test_agent.py`

**Interfaces:**
- Consumes: State 字段 `route`、`order`、`resolved_message`、`user_message`
- Produces:
  - `VERDICT_TOOL = "record_refund_verdict"`；`class RefundVerdictArgs(BaseModel): decision: Literal["eligible","not_eligible","not_applicable"]; reason: str(strip, 1..300)`
  - `agent_tools` 处理该工具：校验失败回填错误载荷；成功写 `refund_verdict = {"order_id": state["order_id"], "decision", "reason"}`，**仅当 `state["route"] == "refund_flow"` 且 `state["order"]` 不为 None**，否则返回 `{"ok": false, "error": "No order is under review."}` 且不写 State
  - 工具绑定：`route == "refund_flow"` 时绑定 `[...ch05 工具, offer_human_options, record_refund_verdict]`，否则 ch05 原工具集（同一子图内按 State 选择预先 `bind_tools` 好的两套模型）
  - `prompts.agent.standardized_message(resolved: str) -> SystemMessage`（`Standardized question for this turn: ...`）——`agent_llm` 在 `resolved_message != user_message` 时追加，所有路由都加
  - `prompts.agent.refund_message(order: dict | None) -> SystemMessage`：有订单 → 「Refund decision」段 + 订单摘要（spec §6.1 文案要点：只依据订单数据和证据判断能否退 / 换 / 修，问的不是资格就 `not_applicable`，必须调用一次 `record_refund_verdict`，再向客户说明并标 `[n]`，不承诺金额 / 到账时间）；无订单 → 「只回答通用政策，不要调用 record_refund_verdict」
  - `agent_llm` 在 `route == "refund_flow"` 时追加 `refund_message(state["order"])`（位于证据消息之前）

- [ ] **Step 1: 写失败测试**
  - `test_refund_mode_binds_verdict_tool` / `test_business_mode_has_no_verdict_tool`：检查 fake 模型收到的 tools 名称集合。
  - `test_verdict_written_with_state_order_id`：模型调 `record_refund_verdict({"decision":"eligible","reason":"Within 7 days"})`，State `order_id="1003"` → `refund_verdict == {"order_id":"1003","decision":"eligible","reason":"Within 7 days"}`；模型参数里即使带 `order_id` 也被忽略（schema 无此字段 → 校验报错回填，State 不写）。
  - `test_verdict_without_order_rejected`：`order=None` → ToolMessage 含 `No order is under review.`，`refund_verdict is None`。
  - `test_invalid_verdict_args_reported_back`：`decision="maybe"` → 错误载荷回填，模型第二步可纠正。
  - `test_standardized_message_added_only_when_different`。
  - `test_refund_message_has_no_phone`：订单摘要系统消息里不含 `1380000`。
- [ ] **Step 2:** 运行 → FAIL
- [ ] **Step 3: 实现**
- [ ] **Step 4:** `uv run pytest` → 全绿（ch05 的 Agent 测试要回归通过）
- [ ] **Step 5: 提交** `feat(ch06): refund verdict control tool and refund-mode agent prompt`

### Task 6: `refund_flow` 子流程节点与主图接线

**Files:**
- Create: `app/graph/refund.py`
- Modify: `app/graph/builder.py`、`app/api/deps.py`、`app/graph/nodes.py`（`log_turn` 汇总日志 `order_lookup=`、`queries=`、`verdict=`）、`app/graph/state.py`
- Test: `tests/graph/test_refund_flow.py`（用 `InMemorySaver` 编译主图；fake pipeline 实现 `run_many`；fake expander）

**Interfaces:**
- Consumes: Task 1 `picker_orders` / `order_summary`；Task 2 `run_many` / `Expander`；Task 5 `refund_verdict`；ch02 `ToolRegistry.execute`
- Produces（`app/graph/refund.py`）：
  - `ORDER_ID_RE = re.compile(r"(?<!\d)\d{4,12}(?!\d)")`
  - `extract_order(state) -> dict`：写 `order_id`（第一个匹配或 None）
  - `make_pick_order() -> Node`：`interrupt({"kind":"order_picker","orders":picker_orders(user_id),"allow_policy_only":True,"reason":"missing"|"not_found"})`，返回值 `{"order_id": str|None}`；校验 `order_id` 为 None 或在 `orders` 的 id 里，否则 `raise ValueError`；写 `order_id`、`order_lookup="policy_only"` 或保持待查
  - `make_fetch_order(registry, session_factory, max_results) -> Node`：调 `query_order`（`ToolRegistry.execute`，`ToolContext` 同 ch05），found → `order=<payload["order"]>`、`order_lookup="found"`；not found → `order_lookup="not_found"`、`order_id=None`
  - `make_expand_query(expander: Expander) -> Node`：实体提示 = `order["items"][*]["name"]`（无订单则 `[]`），写 `queries`
  - `make_retrieve_multi(pipeline) -> Node`：`run_many(resolved_message, queries)`，写字段同 ch05 `retrieve`
  - `refund_options(state) -> dict`：按 spec §6.2 表写 `human_options` / `refund_draft` / `ticket_draft`（`not_applicable` 保留 Agent 自己的选项；无订单不改 Agent 选项也不给 refund）
  - 条件边：`after_extract`（有 id → `fetch_order`，否则 `pick_order`）；`after_fetch`（found → `expand_query`；not_found 且本轮未弹过 picker → `pick_order`（`reason="not_found"`）；从 picker 选来的订单必然 found）；`after_pick`（有 id → `fetch_order`，None → `expand_query`）
  - 主图：`refund_flow → extract_order`；`confidence_gate` 复用（strong → `agent`，weak → `fallback_reply`）；`agent` 之后若 `route == "refund_flow"` → `refund_options → log_turn`，否则直接 `log_turn`
  - `GraphDeps` 新增 `expander`、`registry`、`session_factory`、`max_results`（`resolver` / `history_turns` 已由 Task 3 加入）；`app/api/deps.py` 同步接线 `build_expander(...)`

- [ ] **Step 1: 写失败测试**
  - `test_order_id_in_message_skips_picker`：「Can order 1003 be returned?」→ trace 含 `extract_order>fetch_order>expand_query>retrieve_multi>confidence_gate>agent_llm`、无 `pick_order`。
  - `test_missing_order_interrupts_with_picker`：无订单号 → 运行后 `aget_state` 的 `next == ("pick_order",)`，中断值 `kind=="order_picker"`、`reason=="missing"`、`orders` 非空且无 `phone` 键；MySQL `messages` 行数不变。
  - `test_resume_with_order_finishes_and_logs_once`：`Command(resume={"order_id":"1003"})` → 走完，`log_turn` 写入 Human(原话) + 最终 AI 各 1 行。
  - `test_resume_policy_only_has_no_refund_option`：resume `{"order_id": None}` → 无 `fetch_order`、无 `refund` 选项、`order_lookup=="policy_only"`。
  - `test_pick_order_rerun_emits_nothing`：续跑全过程中 custom 事件里没有任何 `order_picker` / 订单相关事件（卡片由 runner 转发，Task 7）。
  - `test_not_found_order_opens_picker_once`：消息含 9999 → `reason=="not_found"` 的中断。
  - `test_extract_order_takes_first_and_ownership_still_checked`：消解句含「1012 and 1003」、user=customer-a → 取 1012 → `query_order` 归属不过 → `not_found` picker。
  - `test_refund_subflow_model_calls_only_expand_and_agent`：fake expander、fake agent 模型计数；`fetch_order` / `retrieve_multi` 不调任何模型。
  - `test_refund_options_by_verdict`（参数化）：eligible → `["refund"]` + `refund_draft={"order_id":"1003"}`；not_eligible → `["human","ticket"]` + `ticket_draft.ticket_type=="after_sales"`；not_applicable + Agent 自调 offer(["human"]) → `["human"]`；missing → `["human","ticket"]`、日志 `verdict=missing`。
  - `test_weak_evidence_in_refund_flow_falls_back`：`run_many` 返回 low_confidence → `fallback_reply`，入低置信度池。
  - `test_resume_with_unoffered_order_raises`：resume `{"order_id":"1012"}`（customer-a 的卡片里不含）→ 节点抛 `ValueError`。
- [ ] **Step 2:** 运行 → FAIL
- [ ] **Step 3: 实现**；先用 Context7 核对 `interrupt` 在 async 节点、带 `subgraphs=True` / `version="v2"` 的 `astream` 下的表现与 `StateSnapshot.tasks[*].interrupts` 字段名。
- [ ] **Step 4:** `uv run pytest` → 全绿
- [ ] **Step 5: 提交** `feat(ch06): deterministic refund subflow with order picker interrupt`

### Task 7: Runner 续跑入口、`order_picker` 事件与 `/api/chat/resume`

**Files:**
- Modify: `app/graph/runner.py`、`app/api/routes/chat.py`、`app/core/sse.py`、`app/schemas/chat.py`、`.env.example`（第 6 章段落，Global Constraints 的 8 个键）
- Test: `tests/graph/test_runner_resume.py`、`tests/api/test_chat.py`

**Interfaces:**
- Consumes: Task 6 的中断值格式
- Produces:
  - `@dataclass(frozen=True) class OrderPicker: orders: list[dict]; allow_policy_only: bool; reason: str`；`@dataclass(frozen=True) class Paused: pass`（流末尾标记）
  - `GraphEvent = TextDelta | ToolStatus | Citations | Options | OrderPicker | Paused`
  - `GraphRunner.stream_turn(conversation_id, message, *, user_id)`：不再取 `prev_ai_message`；流结束后 `aget_state`，若有 `pick_order` 中断 → 依次 yield `OrderPicker(...)`、`Paused()`
  - `GraphRunner.pending_picker(conversation_id) -> dict | None`（中断值或 None）
  - `GraphRunner.resume_turn(conversation_id, order_id: str | None, *, user_id) -> AsyncIterator[GraphEvent]`：同一把会话锁内重新读快照；无 picker 中断 → `raise NoPendingSelection`；`order_id` 不为 None 且不在中断 `orders` 里 → `raise OrderNotOffered`；否则 `astream(Command(resume={"order_id": order_id}), ...)`，事件转发与中断检测同 `stream_turn`
  - `create_ticket` 的「未完成运行」判断保持 `snapshot.next` 非空 → `no_option`
  - SSE：`order_picker_event(picker: OrderPicker)`（event 名 `order_picker`，data `{"orders","allow_policy_only","reason"}`）；`done_event(conversation_id, paused: bool = False)` 载荷加 `"paused"`
  - `ResumeRequest(BaseModel): conversation_id: int(ge=1); user_id: str(1..64, strip); order_id: str | None = Field(default=None, pattern=r"^\d{4,12}$")`
  - `POST /api/chat/resume`（SSE）：归属 404 → 预检 `pending_picker` 为 None → 409 `No order selection is pending for this conversation.`；`order_id` 不在列表 → 422（在打开 SSE 之前用普通 HTTP 错误返回；锁内二次校验失败时以 `error` 事件结束）

- [ ] **Step 1: 写失败测试**
  - `test_stream_turn_yields_picker_then_paused`：无订单号退款问题 → 事件末尾为 `OrderPicker`、`Paused`；无 `Options`。
  - `test_resume_turn_completes_flow`：随后 `resume_turn(cid, "1003")` → 有 `TextDelta`，之后快照 `next == ()`、MySQL 新增 2 行消息。
  - `test_new_message_abandons_pending_picker`：中断后直接 `stream_turn` 新消息 → 正常完成；被放弃那一轮的原话不在 `messages` 里。
  - `test_resume_after_new_message_is_409`（API）：中断 → 新消息完成 → `POST /api/chat/resume` → 409。
  - `test_resume_rejects_order_not_offered`（API）：customer-a 的会话 resume `"1012"` → 422，快照仍停在 `pick_order`。
  - `test_resume_other_users_conversation_404`（API）。
  - `test_resume_without_pending_409`（API）。
  - `test_resume_sse_event_order`（API）：`conversation → message... → done`；暂停那轮 `order_picker` 在 `done` 前且 `done.paused == true`。
  - 回归：ch05 `test_prev_ai_message_is_last_assistant_reply` 删除，改为 `test_history_window_comes_from_checkpoint`（第二轮 resolver 收到第一轮的 user / assistant 文本）。
- [ ] **Step 2:** 运行 → FAIL
- [ ] **Step 3: 实现**；Context7 核对 FastAPI `EventSourceResponse` 下在开流前抛 `HTTPException` 的写法（参照现有 `resolve_conversation` 依赖的做法）。
- [ ] **Step 4:** `uv run pytest` → 全绿
- [ ] **Step 5: 提交** `feat(ch06): resume endpoint and order_picker SSE event`

### Task 8: 退款工单接口

**Files:**
- Modify: `app/graph/runner.py`、`app/api/routes/tickets.py`、`app/schemas/chat.py`、`app/tools/definitions/ticket.py`（**不改签名**；它调用的 `find_pending` 已在 Task 1 排除退款单，本文件无需改动则不改）
- Test: `tests/api/test_refund_tickets.py`、`tests/graph/test_runner_ticket.py`

**Interfaces:**
- Consumes: Task 1 仓储接口；Task 6 `refund_draft` / `human_options`
- Produces:
  - `REFUND_REASONS: dict[str, str]`（Global Constraints 的 6 个值 → 标签），放 `app/schemas/chat.py`
  - `RefundTicketRequest(BaseModel): user_id; reason: Literal[6 个键]; note: str = Field(default="", max_length=500)`；`RefundTicketResponse: ticket_no: str; existing: bool`
  - `GraphRunner.create_refund_ticket(conversation_id, user_id, reason, note) -> TicketOutcome`：锁内读快照；`snapshot.next` 非空或 `"refund" not in human_options` 或 `refund_draft is None` → `no_option`；`find_pending_refund(cid, order_id)` 命中 → existing；否则 `TicketRepository.create(..., TicketType.after_sales, order_id=..., refund_reason=reason)`，`description = f"Refund request for order {order_id}. Reason: {label}." + (f" Note: {note}" if note else "")`；`TicketLimitError` → `failed`（limit 文案）；之后同 ch05：先写 MySQL 助手消息 `A refund ticket {no} has been submitted for order {order_id}.`（existing：`Your open refund ticket {no} already covers order {order_id}.`），再 `aupdate_state(..., as_node="log_turn")` 清 `human_options` / `refund_draft`
  - `POST /api/conversations/{conversation_id}/refund-tickets`：404 / 409 `No refund option is available for this conversation.` / 422（FastAPI 校验 + limit）/ 503 / 200

- [ ] **Step 1: 写失败测试**
  - `test_refund_ticket_created_with_columns`：eligible 一轮后 POST → 200、`existing=false`，`tickets` 行 `order_id=="1003"`、`refund_reason=="defective"`、类型「售后」。
  - `test_refund_ticket_twice_is_409_then_existing_on_new_offer`：再 POST → 409；再跑一轮 eligible（同订单）后 POST → `existing=true`。
  - `test_refund_ticket_invalid_reason_422`。
  - `test_refund_ticket_without_offer_409`：上一轮 not_eligible（只有 human/ticket）→ 409。
  - `test_refund_ticket_other_user_404`。
  - `test_plain_ticket_not_swallowed_by_refund_ticket`：先提退款单，同会话再走 ch05 建工单按钮（after_sales）→ 新建，不是 existing。
  - `test_refund_ticket_appends_history_message`：之后快照 `messages[-1]` 为退款提交的助手消息，MySQL 同步。
- [ ] **Step 2:** 运行 → FAIL
- [ ] **Step 3: 实现**
- [ ] **Step 4:** `uv run pytest` → 全绿
- [ ] **Step 5: 提交** `feat(ch06): refund ticket endpoint on tickets table`

### Task 9: 意图 Prompt 打磨 + 意图评估集（评估代替 TDD）

**Files:**
- Modify: `evals/intent_cases.jsonl`（重标）、`evals/run_intent_eval.py`、`app/prompts/intent.py`
- Report: `evals/reports/intent-*.md`

**Interfaces:**
- Consumes: Task 4 `build_classifier` / `IntentDecision`
- 用例格式：`{"id", "message"(已消解的问法), "history": [{"role","text"}], "expect"}`

- [ ] **Step 1: 重标评估集**：9 类每类 ≥10、共 ≥100、约 20% 中文；`human` ≥10（含「气死了给我找真人」这类投诉 / 人工边界，期望 human；只发泄不满的期望 complaint）；`other` ≥10 怪问题；带订单号的退货 → `after_sales`、无订单的退货政策 → `refund_return`（spec §4.3 标注规则）；保留 ch05 的价格库存 → order、店铺政策 → product_inquiry、追问短回答（改用 `history` 字段表达）样例。
- [ ] **Step 2: 改评估脚本**：通过条件 = 总体准确率 ≥ 0.90、`complaint` 与 `human` 召回 == 1.0、`other` 精确率 ≥ 0.90、JSON 解析成功率（`error is None` 的比例）== 1.0；报告加混淆矩阵（9 类）、按 confidence 分桶（<0.6、0.6–0.8、≥0.8）的准确率；不满足 exit 1。
- [ ] **Step 3: 跑** `make eval-intent` → 记录结果
- [ ] **Step 4: 未达标就改 prompt 重跑**，每轮在 `dev-notes/ch06.md` 记一行（改了什么 / 准确率变化）；依据分桶结果确认或调整 `INTENT_MIN_CONFIDENCE`（改动需同步 `.env.example`、config 默认值和 spec——改阈值前先问用户）。
- [ ] **Step 5:** `uv run pytest` 仍全绿（prompt 改动不应破坏单测）
- [ ] **Step 6: 提交** `eval(ch06): 9-intent eval set and tuned intent prompt`

### Task 10: 消解评估、多轮对话评估、扩写效果对比（评估代替 TDD）

**Files:**
- Create: `evals/resolve_cases.jsonl`、`evals/run_resolve_eval.py`、`evals/dialogue_cases.jsonl`、`evals/run_dialogue_eval.py`、`evals/run_expand_eval.py`
- Modify: `app/prompts/resolve.py`、`app/prompts/expand.py`（按结果打磨）、`Makefile`（`eval-resolve`、`eval-dialogue`、`eval-expand`）

**Interfaces:**
- `resolve_cases`：`{"id","history":[...],"message","must_contain":[...],"must_not_contain":[...],"kind":"coref"|"complete"|"unresolvable"}`；打分：大小写不敏感子串匹配。通过：`coref` 补全正确率 ≥ 0.90；`complete` 与 `unresolvable` 中 `must_not_contain` 命中数 == 0。
- `dialogue_cases`：`{"id","turns":[{"user","assistant","expect_intent","must_contain":[...]}]}`；脚本逐轮把前面各轮的 `user` / `assistant` 当历史，跑 resolver + classifier（不调 Agent）。通过：每一轮 intent 与 must_contain 都对（100%）。
- `run_expand_eval`：从 `evals/rag_cases.jsonl` 选出退款 / 售后相关用例（按其已有字段筛选，筛选条件写进脚本 docstring），分别跑 `run(rewrite=True)` 与「resolver → expander → `run_many`」，输出 Recall@k、Hit@1 两列对比到 `evals/reports/expand-*.md`；判定：`run_many` 的 Hit@1 不低于 `run`。

- [ ] **Step 1: 写 `resolve_cases.jsonl`（≥30 条，三种 kind 都有，含中文原话）** 和评估脚本
- [ ] **Step 2: 写 `dialogue_cases.jsonl`**：≥3 段、每段 ≥5 轮，覆盖「问物流 → 『这个能退吗』/ 要退款 → 聊回物流」，其中一段的退款轮无订单号；assistant 文本写成真实客服会回的样子（含订单号与商品名）
- [ ] **Step 3: 跑** `make eval-resolve`、`make eval-dialogue` → 未达标改 prompt 重跑（每轮记 dev-notes）
- [ ] **Step 4: 跑** `make eval-expand`（需 MySQL + Milvus + GPU），结果写 dev-notes；Hit@1 下降则改扩写 prompt，仍下降则停下来问用户
- [ ] **Step 5:** `uv run pytest` 全绿
- [ ] **Step 6: 提交** `eval(ch06): resolve, multi-turn dialogue and expansion evals`

### Task 11: 端到端演示脚本

**Files:**
- Create: `scripts/demo_ch06.ps1`、`scripts/payloads/ch06_*.json`
- Modify: `Makefile`（`demo-ch06`）
- Output: `dev-notes/ch06-demo-output.txt`

- [ ] **Step 1: 写演示脚本**（参照 `scripts/demo_ch05.ps1`）：
  1. 怪问题（例 "What's the capital of the moon's favourite colour?"）→ 回复 == `OTHER_REPLY`，日志 `intent=other`（验收 2）
  2. 同一会话两轮：「What did I buy in order 1003?」→「这个能退吗」→ 打印服务日志里该轮的 `resolve_reference` 后 trace：`route=refund_flow`、`fetch_order`、`expand_query`、`retrieve_multi`、`agent_llm`（验收 3）
  3. 不带订单号「I want a refund」→ 输出 `order_picker` 事件与 `done.paused=true`；随后调 `/api/chat/resume` 选 1003 → 子流程走完（验收 4 的后端部分）
  4. eligible 时调退款工单接口提交一张（reason=`defective`）
- [ ] **Step 2: 运行**（真实上游 + MySQL + Milvus + GPU，先 `make db-migrate-ch06`），输出写 `dev-notes/ch06-demo-output.txt`
- [ ] **Step 3: 提交** `docs(ch06): end-to-end demo script and output`

---

**计划之后（不在本计划的 TDD / review 流程内）**：前端 Vibe Coding——订单卡片、续跑、退款单表单（spec §13 契约），按用户描述逐步改，最后浏览器实测验收 4 并截图到 `dev-notes/ch06-assets/`；然后整分支 code review → finish。
