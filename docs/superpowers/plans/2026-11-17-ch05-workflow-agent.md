# Ch05 Workflow 骨架 + ReAct 主力 Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 `/api/chat/stream` 从单函数 `ChatService` 换成 LangGraph 图：确定性分流做骨架、手写 ReAct 子图做主力 Agent、`AsyncSqliteSaver` 持久化，外加热身用的裸 Agent 循环、建工单接口和前端两个按钮。

**Architecture:** 主图节点 `resolve_reference → classify_intent → route →（retrieve → confidence_gate）→ agent | fixed replies → log_turn`；Agent 是编译后的子图 `agent_llm ⇄ agent_tools`，工具执行走 ch02 `ToolRegistry.execute`。所有对前端的输出（文本 delta、工具状态、引用、选项）都由节点通过 `get_stream_writer()` 写入 `custom` 流，`GraphRunner` 只订阅 `custom` 流并转成现有的 SSE 事件——内部 LLM 调用（意图识别、改写）天然不会泄漏。本轮新消息先累积在 `turn_messages`，只有 `log_turn` 才并入持久的 `messages`，所以失败轮次不会污染历史。

**Tech Stack:** Python 3.12、LangGraph（`StateGraph`、`get_stream_writer`、`astream(stream_mode="custom", subgraphs=True)`）、`langgraph-checkpoint-sqlite`（`AsyncSqliteSaver`）、langchain-openai `ChatOpenAI`、`openai` SDK（只在热身裸循环里用）、FastAPI SSE、原生 JS。

**Spec:** `docs/superpowers/specs/2026-11-17-ch05-workflow-agent-design.md`

## Global Constraints

- 技术选型定死：LangGraph + `AsyncSqliteSaver` + 原生前端；走不通就停下来问用户，不换方案。
- 每个任务动手前，凡涉及 LangGraph / langchain-openai / openai SDK / FastAPI 的 API，先用 Context7 查当前文档（本计划已核对：`get_stream_writer` 在 Python ≥3.11 的 async 节点可用；子图的流需要 `subgraphs=True`；`AsyncSqliteSaver.from_conn_string(path)` 是 async 上下文管理器；`aget_state(config)` / `aupdate_state(config, values, as_node=...)`）。
- 全英文：所有话术、提示词、按钮文案英文；客服模拟名 **Kitty**。
- 意图枚举值：`logistics`、`order`、`product_inquiry`、`refund_return`、`after_sales`、`complaint`、`chitchat`；失败值 `unknown`。
- 出口：`knowledge` = {`product_inquiry`, `refund_return`}；`business` = {`logistics`, `order`, `after_sales`, `unknown`}；`complaint`；`chitchat`。
- Agent 工具集严格为 `query_order`、`query_logistics`、`query_product`、`offer_human_options`；**不得**含 `create_ticket`、`query_faq`。
- 后端任何路径都不得自动建工单或转人工；闲聊 / 投诉 / 兜底路径不得调用聊天模型（意图识别那一次除外）。
- ch02 工具签名与行为不改；`ChatService` 保留不删（评估脚本依赖）。
- 配置默认值：`CHECKPOINT_DB_PATH=data/checkpoints.sqlite`、`AGENT_MAX_STEPS=5`、`AGENT_TOKEN_BUDGET=8000`、`INTENT_TIMEOUT_SECONDS=8`。
- 日志不打印用户原文和工具结果。
- 每完成一个任务，往 `dev-notes/ch05.md` 追记一段（用户原话 / 关键产出 / 纠偏 / 翻车返工），和任务代码同一个提交或紧随其后单独提交。
- 测试命令：`uv run pytest`（默认排除 mysql / milvus / gpu 标记）。

## Review Focus

1. **同一会话并发两条消息**（用户连点发送 / 两个标签页）：checkpointer 同一 thread 并发写会互相覆盖 `messages`。期望：同一 `conversation_id` 的轮次串行执行（`GraphRunner` 按会话加 `asyncio.Lock`）。→ Task 6 加测试 `test_same_conversation_turns_are_serialized`。
2. **客户端中途断开 SSE**（关页面 / 点停止）：期望本轮不写 MySQL、下一轮 `messages` 里没有半截内容。→ Task 6 加测试 `test_cancelled_turn_leaves_history_untouched`。
3. **Agent 返回非法 JSON 参数或调用不存在 / 被禁用的工具**（例如模型凭旧历史调 `create_ticket`）：期望返回 ch02 风格错误 `ToolMessage` 给模型、绝不执行。→ Task 4 加测试 `test_disallowed_tool_is_rejected_not_executed`。
4. **点过期或伪造的「建工单」**（上一轮的按钮、别人的会话、没有选项的会话）：期望 409 / 404，不写表。→ Task 7 测试覆盖。
5. **意图识别返回枚举外的值或空 / 超时**：期望 `unknown` → 业务出口，不抛异常、不走闲聊。→ Task 3 加测试 `test_classifier_out_of_enum_is_unknown`。

---

## File Structure

| 文件 | 职责 |
|---|---|
| `app/agent/__init__.py`, `app/agent/bare_loop.py` | 热身：纯 `openai` SDK 裸循环 |
| `scripts/ch05_bare_loop.py` | 热身演示脚本 |
| `app/graph/__init__.py` | 包 |
| `app/graph/state.py` | `TurnState`、意图 / 出口常量、`turn_input()`、`stream_*` 小工具 |
| `app/graph/intent.py` | 意图分类器（prompt 链 + 失败兜底） |
| `app/graph/agent.py` | `offer_human_options` 控制工具、Agent 子图构建 |
| `app/graph/nodes.py` | 主图其余节点（含 `log_turn`） |
| `app/graph/builder.py` | `build_graph()` 组装主图 |
| `app/graph/runner.py` | `GraphRunner`：跑一轮、事件转换、会话锁、建工单 |
| `app/prompts/intent.py`, `app/prompts/agent.py`, `app/prompts/scripts.py` | 意图 prompt、Agent 系统提示词、固定话术 |
| `app/api/routes/chat.py`（改）, `app/api/routes/tickets.py`（新）, `app/api/deps.py`（改）, `app/main.py`（改）, `app/core/sse.py`（改）, `app/core/config.py`（改） | 接线 |
| `app/web/index.html`（改） | 两个按钮 + 确认 |
| `evals/intent_cases.jsonl`, `evals/run_intent_eval.py` | 意图评估 |
| `scripts/demo.ps1`、`scripts/payloads/ch05_*.json`、`README.md`、`Makefile`、`.env.example`、`.gitignore` | 演示与文档 |

---

### Task 1: 祛魅热身——裸 Agent 循环

**Files:**
- Create: `app/agent/__init__.py`, `app/agent/bare_loop.py`, `scripts/ch05_bare_loop.py`
- Test: `tests/agent/__init__.py`, `tests/agent/test_bare_loop.py`

**Interfaces:**
- Produces: `async def run_bare_agent(client: AsyncOpenAI, model: str, messages: list[dict], *, max_steps: int = 5, log: Callable[[str], None] = print) -> BareResult`；`@dataclass BareResult(answer: str | None, steps: int, stopped: Literal["answered", "max_steps"], messages: list[dict])`；常量 `BARE_TOOLS: list[dict]`（OpenAI 格式 JSON Schema：`query_order(order_id)`、`query_logistics(order_id)`）；`def execute_bare_tool(name: str, args: dict) -> dict`（直接调 `app.tools.mock_data.get_order` / `get_logistics`，序列化为 dict；未知工具返回 `{"ok": False, "error": "Unknown tool"}`）。
- 不 import 任何 `langchain*` / `langgraph`（测试里断言）。

- [ ] **Step 1: 写失败测试**（假 client：`client.chat.completions.create(**kw)` 依次返回预设响应对象，用 `types.SimpleNamespace` 构造 `choices[0].message` 带 `content` / `tool_calls`）

```python
async def test_no_tool_call_answers_in_one_step(): ...      # result.steps == 1, stopped == "answered", answer == "Hi"
async def test_tool_result_is_fed_back_then_answers():      # 第 1 次返回 query_logistics(order_id="1001")，第 2 次返回文本
    # 第 2 次 create 收到的 messages 里有 role=="assistant" 带 tool_calls，和 role=="tool"、tool_call_id 对应、content 是 JSON 含 "1001"
    # result.steps == 2
async def test_stops_at_max_steps():                         # 每次都返回工具调用，max_steps=3 → steps == 3, stopped == "max_steps", answer is None
async def test_invalid_json_args_return_error_to_model():    # arguments="{bad" → tool 消息 content 含 "Invalid arguments"
def test_bare_loop_has_no_framework_imports():               # 读 app/agent/bare_loop.py 源码，断言不含 "langchain" 和 "langgraph"
```

- [ ] **Step 2:** `uv run pytest tests/agent -v` → FAIL（模块不存在）
- [ ] **Step 3:** 实现 `app/agent/bare_loop.py`：`while steps < max_steps` 调 `create(model=..., messages=..., tools=BARE_TOOLS)`；把 assistant 消息（含 `tool_calls` 原样转 dict）追加；无 `tool_calls` → 返回答案；有则逐个 `json.loads(arguments)`、执行、追加 `{"role": "tool", "tool_call_id", "content": json.dumps(result)}`；每步 `log(f"step {n}: tool={name} args={args}")` 或 `log(f"step {n}: answer")`。
- [ ] **Step 4:** `uv run pytest tests/agent -v` → PASS
- [ ] **Step 5:** `scripts/ch05_bare_loop.py`：用 `get_settings()` 的 `llm_base_url` / `llm_api_key` / `llm_model` 建 `AsyncOpenAI`（`extra_body` 透传 `llm_extra_body`），system 一句「You are a customer service agent. Use tools to look up orders and shipping.」，用户消息取命令行参数，默认 `"My order 1001 — has it shipped and where is it now?"`；打印每步和最终答案。真实跑一次：`uv run python scripts/ch05_bare_loop.py`，期望看到 ≥1 次 `tool=` 行后有答案；输出贴进 dev-notes。
- [ ] **Step 6:** 提交 `feat: ch05 bare agent loop warm-up (no framework)`；dev-notes 追记「任务 1 完成」。

---

### Task 2: 依赖、配置、State 与固定话术

**Files:**
- Modify: `pyproject.toml`（加 `langgraph`、`langgraph-checkpoint-sqlite`，下限取 `uv add` 解析出的版本）、`app/core/config.py`、`.env.example`（加「Chapter 5」段，四个配置各带一行英文注释）、`.gitignore`（加 `data/checkpoints.sqlite*`）
- Create: `app/graph/__init__.py`, `app/graph/state.py`, `app/prompts/scripts.py`
- Test: `tests/graph/__init__.py`, `tests/graph/test_state.py`, `tests/core/test_config.py`（追加）

**Interfaces:**
- Produces（`app/core/config.py`）：`checkpoint_db_path: str = "data/checkpoints.sqlite"`、`agent_max_steps: int = Field(5, ge=1)`、`agent_token_budget: int = Field(8000, gt=0)`、`intent_timeout_seconds: float = Field(8, gt=0)`。
- Produces（`app/graph/state.py`）：
  - `INTENTS: tuple[str, ...]`（七个，顺序同 Global Constraints）、`UNKNOWN = "unknown"`、`ROUTE_OF: dict[str, str]`（含 `unknown → "business"`）。
  - `class TurnState(TypedDict)`：字段按 spec §5.3，但**全部不带 reducer**（`messages` 也不用 `add_messages`；只由 `log_turn` 返回整份新列表），`trace: list[str]`，`turn_messages: list[AnyMessage]`，`low_confidence: list[dict]`（键 `raw_question`/`source`/`reason`），`citations: list[dict]`（编号证据，`Citation` 的字段）。
  - `def turn_input(conversation_id: int, user_id: str, user_message: str, prev_ai_message: str) -> dict`：返回本轮输入 + 所有「每轮产物」字段的默认值（`intent=""`, `route=""`, `evidence=[]`, `citations=[]`, `standard_question=""`, `top_score=None`, `gate=None`, `human_options=[]`, `ticket_draft=None`, `agent_steps=0`, `agent_tokens=0`, `stop_reason=None`, `trace=[]`, `turn_messages=[HumanMessage(user_message)]`, `low_confidence=[]`, `resolved_message=""`）；**不含** `messages`（保留 checkpoint 里的）。
  - `def visit(state: TurnState, node: str) -> dict`：打 `logger.info("node=%s conversation=%s", node, id)`（logger `app.graph`），返回 `{"trace": [*state["trace"], node]}`。
  - `def emit(event: dict) -> None`：`get_stream_writer()(event)`；事件形状固定四种：`{"type": "delta", "text"}`、`{"type": "tool", "call_id", "name", "status", "ok"}`、`{"type": "citations", "items": [...]}`、`{"type": "options", "options": [...]}`。
- Produces（`app/prompts/scripts.py`）：`chitchat_reply(shop_name: str, agent_name: str) -> str`、`COMPLAINT_REPLY: str`、`FALLBACK_REPLY: str`，文本取 spec §8.1 原文；`HUMAN_OPTIONS_ORDER = ("human", "ticket")`。

- [ ] **Step 1:** 写失败测试：`test_turn_input_resets_every_per_turn_field`（对 `TurnState.__annotations__` 中除 `messages`、`conversation_id`、`user_id`、`user_message`、`prev_ai_message` 外的每个键，`turn_input` 都有该键）；`test_turn_input_has_no_messages_key`；`test_route_of_covers_all_intents_and_unknown`（`ROUTE_OF` 的 key 集合 == `set(INTENTS) | {"unknown"}`，`product_inquiry`/`refund_return` → `knowledge`，`logistics`/`order`/`after_sales`/`unknown` → `business`）；config 测试断言四个默认值。
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** `uv add langgraph langgraph-checkpoint-sqlite`；先用 Context7 确认 `get_stream_writer` 的 import 路径（`langgraph.config`），再实现上述模块。
- [ ] **Step 4:** `uv run pytest` 全量 → PASS（原有用例不回归）
- [ ] **Step 5:** 提交 `feat: ch05 langgraph deps, settings, turn state and fixed scripts`；dev-notes 追记。

---

### Task 3: 意图识别（最简版）+ 评估集

**Files:**
- Create: `app/prompts/intent.py`, `app/graph/intent.py`, `evals/intent_cases.jsonl`, `evals/run_intent_eval.py`
- Modify: `Makefile`（`eval-intent` 目标与 help 行）
- Test: `tests/graph/test_intent.py`

**Interfaces:**
- Consumes: `INTENTS`, `UNKNOWN`（Task 2）。
- Produces: `class IntentResult(BaseModel): intent: str`（description 列出七个合法值）；`INTENT_PROMPT: ChatPromptTemplate`（变量 `message`、`prev_ai_message`）；`Classifier = Callable[[str, str], Awaitable[str]]`；`def build_classifier(model: BaseChatModel, method: str, *, timeout: float) -> Classifier`——调用 `classify(message, prev_ai_message)` 返回七类之一或 `"unknown"`，任何异常 / 超时 / 枚举外 / 空 → `"unknown"` 并 `logger.warning`（不打原文）。

- [ ] **Step 1:** 写失败测试（用 `RunnableLambda` 或现有 fake 让 `with_structured_output` 返回预设；参照 `tests/knowledge/test_query.py` 对 rewriter 的测法）：
  - `test_classifier_returns_valid_intent`（返回 `IntentResult(intent="logistics")` → `"logistics"`）
  - `test_classifier_out_of_enum_is_unknown`（`"shipping"` → `"unknown"`；`""` → `"unknown"`）
  - `test_classifier_timeout_is_unknown`（链 sleep 超过 timeout=0.01）
  - `test_classifier_passes_prev_ai_message`（断言渲染后的 prompt 含上一条助手回复文本）
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现。Prompt 要点照 spec §11：七类各一句定义 + 1–2 例；价格 / 库存 → `order`；某具体订单退款 / 退货进度 → `after_sales`；`product_inquiry` 不含价格库存；「若上一条助手回复在追问订单号 / 手机号等信息，用户的简短回答归入那次追问所属的意图」；用户可能用任何语言。`temperature=0` 的模型由调用方传入。
- [ ] **Step 4:** 跑 → PASS
- [ ] **Step 5（替代 TDD 的验证）：** 写 `evals/intent_cases.jsonl`，每行 `{"id","message","prev_ai_message","expect"}`：每类 ≥10 条、共 ≥70 条；约 20% 中文，必含「订单 1001 的物流到哪了」(`logistics`)、「我要投诉」(`complaint`)；≥8 条追问短回答（`prev_ai_message` 在问订单号 / 手机号，`message` 如 `1001`、`13800001003`）；≥4 条价格库存（`order`）；≥3 条具体订单退款进度（`after_sales`）。`evals/run_intent_eval.py` 按 `run_tool_eval.py` 的风格：真实上游、逐条打印错例、输出准确率、每类召回、混淆矩阵，写 `evals/reports/intent-<timestamp>.md`；总体 <0.9 或 `complaint` / `chitchat` 召回 <1.0 时退出码 1。
- [ ] **Step 6:** `make eval-intent` 跑到达标（不达标就改 prompt 重跑，每轮数字记 dev-notes）。
- [ ] **Step 7:** 提交 `feat: ch05 minimal intent classifier with eval set`；dev-notes 追记（含最终数字与改 prompt 的经过）。

---

### Task 4: 主力 Agent（ReAct 子图）+ Agent 提示词

**Files:**
- Create: `app/prompts/agent.py`, `app/graph/agent.py`
- Test: `tests/graph/test_agent.py`

**Interfaces:**
- Consumes: `TurnState`, `emit`, `visit`（Task 2）；`ToolRegistry.execute`、`ToolContext`（ch02）；`trim_history`（ch01）；`neutralize_history`（ch04）。
- Produces:
  - `AGENT_TOOL_NAMES = ("query_order", "query_logistics", "query_product")`
  - `class OfferHumanOptionsArgs(BaseModel)`：`options: list[Literal["human","ticket"]]`（1–2 个，去重后按 `HUMAN_OPTIONS_ORDER` 排序）、`ticket_type: Literal["after_sales","complaint","inquiry"] | None`（`options` 含 `ticket` 时必填，`model_validator`）、`summary: str`（1–300 字，strip）。`offer_human_options` 用 `@tool(args_schema=...)` 声明，只用于给模型绑定 schema；执行在 `agent_tools` 里本地完成。
  - `def build_agent_prompt(shop_name: str, agent_name: str) -> SystemMessage`（spec §6.3 规则）
  - `def evidence_message(standard_question: str, citations: list[dict]) -> SystemMessage`（标题 `Knowledge evidence`，逐条 `[n] Q: ... A: ...`，顺序即 `citations` 顺序——它已是 ch04 首尾排布）
  - `def build_agent_graph(model: BaseChatModel, registry: ToolRegistry, session_factory, *, shop_name: str, agent_name: str, history_token_budget: int, max_results: int, max_steps: int, token_budget: int, token_counter=count_tokens_approximately) -> CompiledStateGraph`（`StateGraph(TurnState)`，节点 `agent_llm`、`agent_tools`，无 checkpointer——由父图继承）
- 行为（写进实现，测试锁定）：
  - `agent_llm`：消息 = 系统提示 + `neutralize_history(trim_history(state["messages"], budget, counter))` + （`citations` 非空时）`evidence_message` + `state["turn_messages"]`。强制收尾条件：`state["agent_steps"] >= max_steps - 1` 或 `state["agent_tokens"] >= token_budget` → `bind_tools(..., tool_choice="none")`，`stop_reason` 分别记 `max_steps` / `token_budget`。正常：`bind_tools(tools)`。用 `astream` 逐 chunk：文本先 `has_tool_markup` 检查（复用 `app.services.chat_service.has_tool_markup`，命中抛 `EmptyReplyError`），再 `emit({"type":"delta","text":...})`；本轮已有前置文本时，新一步的第一个 delta 前先 emit `"\n\n"`（不写入消息）。tool_call_chunks 按 ch02 的方式聚合原始 args 字符串、严格 `json.loads`；非法则标记 invalid。token：优先 chunk 聚合后的 `usage_metadata["total_tokens"]`，无则 `token_counter(输入消息) + token_counter([输出])`。返回 `turn_messages`（追加 AIMessage）、`agent_steps+1`、`agent_tokens+used`、`stop_reason`（无工具调用时若未设置则 `answered`）、`trace`。强制收尾时忽略 tool_calls；无文本则抛 `EmptyReplyError`。
  - 路由 `after_llm`：最后一条 AIMessage 有 tool_calls 且本次不是强制收尾 → `agent_tools`，否则 `END`。
  - `agent_tools`：逐个 call：先 emit `running`；invalid → ch02 `_INVALID_ARGS` 载荷；名字不在 `AGENT_TOOL_NAMES + ("offer_human_options",)` → `{"ok": false, "error": "Unknown tool"}`；`offer_human_options` → 校验参数（失败返回 `Invalid arguments: ...`），成功写 `human_options`、`ticket_draft={"ticket_type", "description": summary}`（options 不含 ticket 时 `ticket_draft=None`），结果 `{"ok": true}`；其余 → `registry.execute(call, ToolContext(conversation_id, session_factory, max_results, user_id, None))`；emit `done`；追加 `ToolMessage`。返回后回到 `agent_llm`。
  - 绑定给模型的工具对象：从 registry 取 `AGENT_TOOL_NAMES` 对应的 `BaseTool`（给 `ToolRegistry` 加一个只读方法 `get(name) -> BaseTool`，不改已有行为）+ `offer_human_options`。

- [ ] **Step 1:** 写失败测试（`tests.fakes.ToolScriptedChatModel` + `tool_call_chunks`；registry 用 `build_registry(Settings(...))` 或只注册 ch02 工具；`seeded_session_factory`；把子图包进一个最小父 `StateGraph(TurnState)` 用 `astream(stream_mode="custom", subgraphs=True)` 收集事件；用 Context7 核对 v2 chunk 形状后再写收集器）：
  - `test_answers_without_tools_in_one_step`（`agent_steps == 1`、`stop_reason == "answered"`、delta 文本拼起来 == 回复）
  - `test_one_tool_call_then_answer`（`query_logistics {"order_id":"1001"}` → 第二次回复；`turn_messages` 依次 Human/AI(tool_calls)/Tool/AI；tool 事件 running→done ok=True）
  - `test_two_step_order_then_logistics`（第 1 步 `query_order {"phone":"13800001001"}`、第 2 步 `query_logistics {"order_id":"1001"}`、第 3 步文本 → `agent_steps == 3`，两次 tool done）
  - `test_max_steps_forces_final_answer`（`max_steps=2`，模型一直想调工具 → 第 2 次调用 `seen_tool_choice[1] == "none"`、`stop_reason == "max_steps"`）
  - `test_token_budget_forces_final_answer`（`token_budget=1` → 第 2 次调用 `tool_choice == "none"`、`stop_reason == "token_budget"`）
  - `test_offer_human_options_writes_state_not_db`（调 `offer_human_options {"options":["ticket","human"],"ticket_type":"after_sales","summary":"Broken screen"}` → `human_options == ["human","ticket"]`、`ticket_draft == {"ticket_type":"after_sales","description":"Broken screen"}`；tickets 表行数 0）
  - `test_offer_ticket_without_type_is_invalid`（只给 `["ticket"]` 不给 type → ToolMessage 含 `Invalid arguments`、`human_options == []`）
  - `test_agent_tools_exclude_create_ticket_and_query_faq`（`seen_tools[0]` 集合 == `{"query_order","query_logistics","query_product","offer_human_options"}`）
  - `test_disallowed_tool_is_rejected_not_executed`（模型调 `create_ticket` → ToolMessage `Unknown tool`、tickets 表 0 行）
  - `test_evidence_message_included_when_citations_present`（state 带一条 citation → 模型输入里有含 `Knowledge evidence` 和 `[1]` 的 SystemMessage）
  - `test_tool_markup_raises`（文本含 `DSML` → 抛 `EmptyReplyError`）
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现 `app/prompts/agent.py`、`app/graph/agent.py`、`ToolRegistry.get`。开 `stream_usage` 前用 Context7 查 langchain-openai 的写法（构造参数或 `astream(..., stream_usage=True)`），在 `app/core/llm.py` 的 `get_chat_model` 加可选参数 `stream_usage: bool = False` 透传。
- [ ] **Step 4:** 跑 → PASS；`uv run pytest` 全量无回归。
- [ ] **Step 5:** 提交 `feat: ch05 ReAct agent subgraph with step and token limits`；dev-notes 追记。

---

### Task 5: 主图节点与组装

**Files:**
- Create: `app/graph/nodes.py`, `app/graph/builder.py`
- Test: `tests/graph/test_graph.py`

**Interfaces:**
- Consumes: Task 2–4 全部；`RetrievalPipeline.run`、`number_evidence`（ch04）；`_low_conf_reason` 的格式（从 `app/services/faq_turn.py` 改为公开 `low_conf_reason(payload: dict) -> str`，原调用点同步改名）；`MessageRepository.append_turn`、`LowConfidenceRow`。
- Produces:
  - `@dataclass GraphDeps(classifier: Classifier, pipeline: RetrievalPipeline, agent: CompiledStateGraph, messages: MessageRepository, shop_name: str, agent_name: str)`
  - `def build_graph(deps: GraphDeps, checkpointer: BaseCheckpointSaver | None) -> CompiledStateGraph`，节点名固定：`resolve_reference`、`classify_intent`、`route`、`retrieve`、`confidence_gate`、`agent`、`complaint_reply`、`chitchat_reply`、`fallback_reply`、`log_turn`。
- 节点行为：
  - `resolve_reference`：`resolved_message = user_message`。
  - `classify_intent`：`intent = await classifier(resolved_message, prev_ai_message)`。
  - `route`：`route = ROUTE_OF[intent]`；条件边按 `route` 去 `retrieve` / `agent` / `complaint_reply` / `chitchat_reply`。
  - `retrieve`：`result = await pipeline.run(resolved_message)`；`citations = [c.to_dict() for c in number_evidence(result.items)]`（仅 `sufficient` 时填，`low_confidence` 时为空）；记 `standard_question`、`top_score`；后端异常直接上抛（runner 发 error）。
  - `confidence_gate`：`gate = "strong" if status == "sufficient" else "weak"`（`retrieve` 把 status 放进 state——给 `TurnState` 加 `retrieval_status: str | None`，Task 2 的 `turn_input` 同步重置为 `None`）；`weak` 时写一行 `low_confidence={"raw_question": user_message, "source": "retrieval_low_conf", "reason": low_conf_reason({...})}`。条件边 `strong → agent`、`weak → fallback_reply`。
  - `complaint_reply` / `chitchat_reply` / `fallback_reply`：`emit` 一个 delta（整句）；`turn_messages` 追加 `AIMessage(话术)`；complaint：`human_options=["human","ticket"]`、`ticket_draft={"ticket_type":"complaint","description": user_message[:1000]}`；fallback：同上但 `"inquiry"`；chitchat：无选项。
  - `log_turn`：若 `citations` 非空且本轮走过 `agent` → `emit({"type":"citations","items": citations})`；若 `human_options` → `emit({"type":"options","options": human_options})`；`await messages.append_turn(conversation_id, turn_messages, low_confidence=[LowConfidenceRow(**r) ...])`；汇总日志一行（spec §9 字段，`tools` 取 `turn_messages` 里 AIMessage 的 tool_call 名，`latency_ms` 由 runner 放进 config 的 `configurable["turn_started"]` 计算）；返回 `{"messages": [*state["messages"], *turn_messages], "trace": ...}`。
- [ ] **Step 1:** 写失败测试（假 classifier 返回指定意图；`tests.knowledge.fakes.make_fake_pipeline` 控制 sufficient / low_confidence / 抛 `KnowledgeUnavailableError`；Agent 用 `ToolScriptedChatModel`；`InMemorySaver`；`seeded_session_factory` 的 `MessageRepository`；一个 `count_calls` 包装断言聊天模型调用次数）：
  - `test_routes_each_intent`（参数化七类 + unknown，断言 `trace`：knowledge 含 `retrieve`、`confidence_gate`；business 含 `agent` 不含 `retrieve`；complaint 含 `complaint_reply`；chitchat 含 `chitchat_reply`；全部以 `log_turn` 结尾）
  - `test_knowledge_strong_passes_evidence_to_agent`（agent 模型输入含 `Knowledge evidence`；结束后有 citations 事件）
  - `test_knowledge_weak_returns_fallback_and_pools`（delta == `FALLBACK_REPLY`；agent 模型调用 0 次；`low_confidence_questions` 表 1 行 `source == "retrieval_low_conf"`；options 事件 `["human","ticket"]`）
  - `test_retrieval_outage_raises_and_writes_nothing`（`messages` 表 0 行、`low_confidence_questions` 0 行）
  - `test_complaint_offers_both_options_without_model`（模型调用 0 次；`ticket_draft.ticket_type == "complaint"`；tickets 表 0 行）
  - `test_chitchat_fixed_reply_without_model`（delta == `chitchat_reply(shop, agent)`；无 options 事件）
  - `test_log_turn_persists_turn_and_merges_messages`（MySQL `messages` 表按序有 user/assistant 行；state `messages` 长度 == 本轮 `turn_messages` 长度）
  - `test_options_event_comes_after_text`（事件序列中 options 在最后一个 delta 之后）
  - `test_internal_llm_tokens_not_streamed`（classifier 用 `build_classifier(ScriptedChatModel(chunks=['{"intent":"chitchat"}' 拆成多块]), "json_mode", timeout=5)` 的真实链；收集到的 delta 只有闲聊话术，不含 `intent`）
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现 `nodes.py`（用工厂函数闭包注入依赖）和 `builder.py`。
- [ ] **Step 4:** 跑 → PASS；全量无回归。
- [ ] **Step 5:** 提交 `feat: ch05 workflow graph with hard-coded routing and confidence gate`；dev-notes 追记。

---

### Task 6: GraphRunner、Checkpointer 与聊天接口切换

**Files:**
- Create: `app/graph/runner.py`
- Modify: `app/api/routes/chat.py`, `app/api/deps.py`, `app/main.py`, `app/core/sse.py`
- Test: `tests/graph/test_runner.py`, `tests/api/test_chat.py`（改为通过覆盖 `get_graph_runner` 依赖）、`tests/api/conftest.py`

**Interfaces:**
- Consumes: `build_graph`、`turn_input`、`GraphDeps`。
- Produces:
  - `@dataclass(frozen=True) class Options: options: list[str]`；`GraphEvent = TextDelta | ToolStatus | Citations | Options`（前三个复用 `app.services.chat_service`）
  - `class GraphRunner`：`__init__(self, graph: CompiledStateGraph, registry: ToolRegistry, session_factory, messages: MessageRepository, max_results: int)`；`async def stream_turn(self, conversation_id: int, message: str, *, user_id: str) -> AsyncIterator[GraphEvent]`；`async def create_ticket(self, conversation_id: int, user_id: str) -> TicketOutcome`（Task 7 实现，本任务先不加）。
  - `app/core/sse.py`：`def options_event(options: list[str]) -> ServerSentEvent`（`event="options"`, `data={"options": [...]}`）。
  - `app/api/deps.py`：`get_graph_runner() -> GraphRunner`，从 `app.state.graph_runner` 取（lifespan 建好）；FastAPI 依赖签名 `get_graph_runner(request: Request)`。
- 行为：
  - `stream_turn`：`config = {"configurable": {"thread_id": str(conversation_id), "turn_started": time.monotonic()}}`；`snapshot = await graph.aget_state(config)`；`prev_ai_message` = `snapshot.values.get("messages", [])` 中最后一条 `AIMessage` 且无 tool_calls 的 `.text`（无则 `""`）；按会话 `asyncio.Lock`（`dict[int, Lock]`）串行；`async for chunk in graph.astream(turn_input(...), config, stream_mode="custom", subgraphs=True, version="v2")` 把 `chunk["data"]` 转成事件（形状以 Context7 核对为准）。
  - lifespan：`async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_db_path) as saver:` 构建 `GraphDeps`（classifier 用 `get_chat_model(settings, temperature=0)`；agent 用 `get_chat_model(settings, stream_usage=True)`；pipeline 用 `get_pipeline()`）→ `build_graph(deps, saver)` → `app.state.graph_runner = GraphRunner(...)`；`yield` 在 `async with` 内部。确保 `data/` 目录存在（`Path(...).parent.mkdir(parents=True, exist_ok=True)`）。
  - `chat.py`：依赖改为 `GraphRunner`，事件映射新增 `Options → options_event`，其余不变（`conversation` 开头、异常 → `error`、正常 → `done`）。
- [ ] **Step 1:** 写失败测试（`GraphRunner` 用 `AsyncSqliteSaver.from_conn_string(":memory:")` 或 `tmp_path` 文件）：
  - `test_second_turn_sees_first_turn_messages`（第 2 轮 agent 模型输入含第 1 轮用户消息）
  - `test_prev_ai_message_is_last_assistant_reply`（第 2 轮 classifier 收到的第二个参数 == 第 1 轮回复）
  - `test_per_turn_fields_reset`（第 1 轮投诉产生 options；第 2 轮闲聊结束后 state `human_options == []`、`ticket_draft is None`、`trace` 不含 `complaint_reply`）
  - `test_failed_turn_does_not_pollute_history`（第 1 轮 agent 模型抛错 → 迭代抛异常；第 2 轮正常；state `messages` 只含第 2 轮内容；MySQL 只有第 2 轮）
  - `test_cancelled_turn_leaves_history_untouched`（收到第一个 delta 后 `aclose()` 生成器 → state `messages` 为空、MySQL 0 行）
  - `test_same_conversation_turns_are_serialized`（两个 `stream_turn` 并发、用带 `asyncio.Event` 的慢 fake classifier 证明第二个在第一个结束前不进入 classifier；最终 state `messages` 含两轮共 4 条）
  - `test_checkpoint_survives_new_runner`（同一 sqlite 文件，新建 saver 和 runner，第 2 轮仍看得到第 1 轮）
  - API：`test_stream_emits_options_before_done`（覆盖 runner 依赖为 fake，SSE 顺序 `conversation, message, options, done`）；原 `tests/api/test_chat.py` 中针对 `ChatService` 行为的用例迁到 `tests/services/test_chat_service.py` 已覆盖处或删除重复（`ChatService` 自身单测保留）。
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现。若 `astream` 在节点异常后 checkpoint 留下 pending writes 导致下一轮带新输入仍不从 START 开始，用 Context7 查清楚后处理（本计划的设计是 `messages` 只在 `log_turn` 写入，所以只要新输入从 START 开始即可）；遇到走不通的情况停下来问用户。
- [ ] **Step 4:** 跑 → PASS；全量无回归。
- [ ] **Step 5:** 手工冒烟：`uv run uvicorn app.main:app --port 8000`（需 `make db-up`、GPU），curl 一条闲聊，确认 `data/checkpoints.sqlite` 生成、日志有 `node=` 与 `turn ` 行。
- [ ] **Step 6:** 提交 `feat: ch05 graph runner with sqlite checkpointer behind /api/chat/stream`；dev-notes 追记。

---

### Task 7: 建工单接口

**Files:**
- Create: `app/api/routes/tickets.py`
- Modify: `app/graph/runner.py`（`create_ticket`）、`app/main.py`（include router）、`app/schemas/chat.py`（`TicketRequest`、`TicketResponse`）
- Test: `tests/graph/test_runner_ticket.py`, `tests/api/test_tickets.py`

**Interfaces:**
- Produces:
  - `class TicketRequest(BaseModel): user_id`（同 `ChatRequest.user_id` 约束）；`class TicketResponse(BaseModel): ticket_no: str; ticket_type: str; existing: bool`
  - `@dataclass TicketOutcome(status: Literal["created","no_option","failed"], ticket_no: str | None = None, ticket_type: str | None = None, existing: bool = False, error: str | None = None)`
  - `GraphRunner.create_ticket(conversation_id, user_id) -> TicketOutcome`：在该会话的锁内：`aget_state` → `human_options` 不含 `ticket` 或 `ticket_draft is None` → `no_option`；否则 `registry.execute({"id": "ticket_button", "name": "create_ticket", "args": {"description", "ticket_type"}, "type": "tool_call"}, ToolContext(...))`；`ok=false` → `failed`（error 取载荷 `error`）；成功 → 往 state 追加 `AIMessage(f"A support ticket {ticket_no} has been created for this conversation.")`（`aupdate_state(config, {"messages": [...全量...], "human_options": [], "ticket_draft": None}, as_node="log_turn")`）、`messages.append_turn(conversation_id, [同一条 AIMessage])` → `created`。
  - 路由 `POST /api/conversations/{conversation_id}/tickets`：先 `ConversationRepository.get_owned`（`None` → 404 `Conversation not found.`；DB 异常 → 503）；`no_option` → 409 `No ticket option is available for this conversation.`；`failed` 且 error 为 ch02 `_UNAVAILABLE` / `_TIMEOUT` 文案 → 503，其他 → 422 带 error；`created` → 200 `TicketResponse`。
- [ ] **Step 1:** 写失败测试：
  - `test_ticket_created_after_complaint`（先跑一轮投诉，再 `create_ticket` → `created`、tickets 表 1 行 `ticket_type == "投诉"`、`description` == 用户原话、state `human_options == []`、state 与 MySQL `messages` 最后一条含 ticket_no）
  - `test_no_option_without_offer`（闲聊之后 → `no_option`，tickets 0 行）
  - `test_stale_option_after_next_turn`（投诉 → 再发一条闲聊 → `create_ticket` → `no_option`）
  - `test_click_after_success_is_no_option`（投诉 → 建单成功 → 立刻再调一次 → `no_option`，选项已被清空）
  - `test_second_complaint_ticket_returns_existing`（投诉 → 建单 → 再投诉 → 建单 → `existing == True`、tickets 表仍 1 行）
  - API：`test_ticket_404_for_other_user`、`test_ticket_409_without_option`、`test_ticket_200_shape`
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现。
- [ ] **Step 4:** 跑 → PASS；全量无回归。
- [ ] **Step 5:** 提交 `feat: ch05 user-triggered ticket endpoint`；dev-notes 追记。

---

### Task 8: 前端两个按钮与确认交互

**Files:**
- Modify: `app/web/index.html`

**Interfaces:**
- Consumes: SSE `options` 事件（Task 6）；`POST /api/conversations/{id}/tickets`（Task 7）。
- 行为照 spec §8.3：
  - `options` 事件 → 在当前助手气泡下渲染按钮行：`human` → `Talk to a human`，`ticket` → `Create a ticket`，human 在前，两个按钮相互独立。
  - `Talk to a human`：不发请求；按钮置为已选并禁用；插入系统提示行 `You've been transferred to a human agent.`；约 1 秒后插入一条署名 **Kitty** 的助手气泡 `Hi, I'm Kitty from customer service. How can I help you today?`（署名区别于默认客服名）。
  - `Create a ticket`：页内确认对话框（文案 `Create a support ticket for this conversation?`，按钮 `Create` / `Cancel`，可键盘 Esc 取消）；确认后按钮显示进行中并禁用 → 200：在按钮行下显示 `Ticket {ticket_no} created. Our team will follow up.` 或 `existing` 时 `You already have an open ticket: {ticket_no}.`，按钮标为已完成；非 200：显示服务端 `detail`，按钮恢复。
  - 用户发出新消息时，页面上所有尚未点击的选项按钮置为禁用（`title="This option has expired"`）。
  - 新会话（New chat）清空不受影响。
- [ ] **Step 1（替代 TDD 的验证）：** 用 `preview_start {name: "api"}` 起服务（需 `make db-up` + GPU），在浏览器面板依次：发 `I want to file a complaint` → 断言出现两个按钮；点 `Talk to a human` → 断言系统提示与 Kitty 气泡出现、Network 无新请求；点 `Create a ticket` → 取消 → 无请求；再点 → 确认 → 出现 ticket 号；查 MySQL `tickets` 表有该号；再发一条消息 → 旧按钮禁用。另开新会话发投诉、不点任何按钮直接问 `Where is order 1001?` → 正常作答、tickets 表无新增。
- [ ] **Step 2:** 实现并重复 Step 1 直到全部通过；截图存 `dev-notes/ch05-assets/`（按钮、转人工、建单成功三张）。
- [ ] **Step 3:** 提交 `feat: ch05 chat page human and ticket buttons`；dev-notes 追记。

---

### Task 9: 验收演示、文档与真实上游验证

**Files:**
- Create: `scripts/payloads/ch05_policy.json`（`Can I return an opened item?`）、`ch05_logistics.json`（`订单 1001 的物流到哪了`）、`ch05_complaint.json`（`我要投诉`）、`ch05_chitchat.json`（`Hi there!`）、`ch05_multistep.json`（`My phone number is 13800001001. Where is the parcel of my order?`）；全部 `user_id: "demo-user"`
- Modify: `scripts/demo.ps1`（新增 ch05 段：五条 curl，每条前一行 `Write-Host` 说明期望；投诉那条之后用返回的 `conversation_id` 调建单接口演示 200；最后提示「检查服务端日志中的 node=retrieve 与 agent_steps」）、`README.md`（新增 Chapter 5 段：架构图、四出口表、配置、`make eval-intent`、热身脚本、Known limitations）、`Makefile`（help 已在 Task 3）
- Create: `dev-notes/ch05-demo-output.txt`

- [ ] **Step 1:** 起服务，`make demo` 跑 ch05 段，把 SSE 输出与对应服务端日志行（`node=` / `turn ` 行）一并存进 `dev-notes/ch05-demo-output.txt`。逐条核对验收：①政策题日志有 `node=retrieve`；②物流题有 `query_logistics` tool 事件和答案；③投诉题有 `options` 事件 `["human","ticket"]` 且 tickets 表无新增，直到调建单接口才 +1；④闲聊题 delta == 固定话术且日志 `agent_steps=0`；⑤多步题日志 `agent_steps>=3`、tools 含 `query_order,query_logistics`。任何一条不过 → 用 superpowers:systematic-debugging 排查，修复走 TDD。
- [ ] **Step 2:** `uv run pytest` 全量 + `make eval-intent` 结果记录。
- [ ] **Step 3:** 提交 `docs: ch05 demo, README and acceptance output`；dev-notes 追记。
