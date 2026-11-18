# Ch05 电商智能客服：Workflow 骨架 + ReAct 主力 Agent — 设计 Spec

- 日期：2026-11-17
- 前置：Ch04 RAG 进阶（`docs/superpowers/specs/2026-11-16-ch04-rag-advanced-design.md`）已合入 main
- 开发记录：`dev-notes/ch05.md`（每个阶段完成即追记，不许收尾时一次性补）

## 1. 意图与目标

**为什么做**：ch01–04 的 `ChatService` 是「一次模型调用 + 最多一轮工具 + 作答」的单函数，所有分支（查订单、查政策、投诉、闲聊）都靠一个大 Prompt 让模型自己决定，行为不确定、每条消息都花模型调用、证据弱也照样进生成。本章把客服升级成生产级架构：**确定性的 Workflow 做骨架**（哪类问题走哪条路写死在代码里），**主力 Agent 作为骨架里的一个核心节点**（只在需要推理和多步工具调用的地方用 ReAct）。

**学习目标（祛魅）**：先不用框架手写一遍最裸的 Agent 循环，看清「Agent 就是一个带工具的 while 循环」，再用 LangGraph 重构；Agent 子图的节点和边与裸循环一一对应。

**全英文**：所有话术（闲聊、投诉安抚、兜底、前端转人工提示、客服问候）和 Agent 回复都用英文；用户可用任何语言提问（验收用例含中文）。转人工后的模拟客服名叫 **Kitty**（对应需求里的「客服小猫」，用户 2026-11-17 定）。

### 目标

1. 祛魅热身：不用任何 Agent 框架（不用 LangChain / LangGraph），直接用 `openai` SDK 手写最裸的 Agent 循环。
2. LangGraph 图骨架：指代消解 → 意图识别 → 按意图分流 → 知识检索 → 置信度闸 → 主力 Agent → 日志记录。
3. 写死的分流规则：七类意图归到四个出口（§4）。
4. 主力 Agent：ReAct 循环，有停止条件（步数）和 token 消耗控制；缺信息就追问；工具只复用 ch02 已有的业务工具。
5. 会话状态用 LangGraph State 贯穿，持久化用 `AsyncSqliteSaver`（用户 2026-11-17 选定方案 B）。
6. 指代消解、意图识别本章只做最简版。
7. 置信度闸：卡在知识类检索之后、进 Agent 之前；证据弱直接回兜底话术，问题记入低置信度池。
8. 转人工、建工单分开，都由用户在前端自选，后端不自动执行。

### 验收（用户原文）

1. 问政策类问题，日志里能看到强制检索节点被走到。
2. 问「订单 1001 的物流到哪了」，Agent 自己调工具作答。
3. 说「我要投诉」，前端出现「转人工」「建工单」两个独立按钮；点「转人工」前端显示「已转接人工客服」并蹦出客服小猫的问候，点「建工单」才写 tickets 表，两者分开，都不点就接着正常对话、不做任何动作。（按 §1 全英文：按钮为 `Talk to a human` / `Create a ticket`，提示与问候见 §8。）
4. 闲聊拿到固定话术。
5. 一个要先查订单再查物流的复杂问题，能看到 ReAct 走了不止一步。

### 非目标（本章不做）

- 意图识别、指代消解的正式版（下一步）。
- 上下文管理策略升级（继续沿用 ch01 的 `trim_history`）、MCP 接入、飞轮入库（低置信度问题只记入现有 `low_confidence_questions` 表，不做后续处理）。
- 正式的置信度检查（留给可观测那章）；ch04 的 LLM 自评（`SelfChecker`）不接进新图。
- 真人客服系统对接（转人工只做前端模拟）。
- 新的业务工具。
- Langfuse 等链路追踪。

### 反目标（技术上能跑也算失败）

- 后端在任何路径下自动建工单或自动转人工。
- 知识类问题绕过检索或置信度闸直接进 Agent。
- 闲聊、投诉路径花了模型调用（意图识别那一次除外）。
- 改写 ch02 工具的签名或行为。

## 2. 约束

- 技术选型定死：LangGraph（图编排 + State + checkpointer）、前端原生 HTML/CSS/JS（只在现有 `app/web/index.html` 上加两个按钮和确认交互）。实现中发现矛盾或走不通，停下来问用户，不得自行换方案。
- 涉及 LangGraph / LangChain / FastAPI / SQLAlchemy / openai SDK 的用法，动手前先用 Context7 查最新文档。已核对：LangGraph 自带的只有 `InMemorySaver`；`AsyncSqliteSaver` 在官方单独包 `langgraph-checkpoint-sqlite` 里；官方没有 MySQL checkpointer。
- 复用：ch03/04 的 `RetrievalPipeline`（`app/knowledge/pipeline.py`）、`number_evidence`（引用编号）、ch02 的 `ToolRegistry.execute`（超时 / 重试 / `user_id` 注入）、`MessageRepository.append_turn`（含 `low_confidence` 行）、ch01 的 `trim_history`。
- 不破坏：ch03 对话挖掘读 MySQL `messages` 表，本章每轮照写；ch02–04 的评估脚本依赖 `ChatService`，保留该类不删。
- TDD；产出不是可单测代码的任务（纯 Prompt、评估数据），把 TDD 换成「拿标注样例 / 评估集跑一遍」。

## 3. 方案（Approaches）

| 方案 | 做法 | 取舍 |
|---|---|---|
| **A（选定）** | 手写主图节点；主力 Agent 是手写子图 `agent_llm ⇄ agent_tools`，工具执行直接调 `ToolRegistry.execute`；Agent 用无副作用的控制工具 `offer_human_options` 建议转人工 / 建工单 | 和裸循环一一对应，祛魅目的最直接；ch02 工具零改动；代码比 B 多一些 |
| B | 用 LangChain `create_agent` 预制 Agent 当节点，中间件做限步 / 限 token | 代码少；但 ToolNode 不认 ch02 工具的 `InjectedToolArg context`，要改 5 个工具签名；循环被封装，违背祛魅 |
| C | 把现有 `ChatService` 包成节点 | 只能一轮工具，做不到验收 5，排除 |

用户 2026-11-17 选 A，并同意 `offer_human_options`（理由：它只往 State 写建议选项，不碰数据库、不调外部系统，不算「新写业务工具」）。

Checkpointer 三选一（用户选 B）：A `InMemorySaver`（自带但重启即丢）；**B `AsyncSqliteSaver`**（官方包、落本地文件、重启不丢）；C 社区 MySQL 实现（非官方，不符合「自带」）。

## 4. 分流规则（写死在代码里）

意图枚举（英文值 / 需求原名）：`logistics` 物流、`order` 订单、`product_inquiry` 商品咨询、`refund_return` 退款退货、`after_sales` 售后、`complaint` 投诉、`chitchat` 闲聊。

| 出口 | 意图 | 路径 |
|---|---|---|
| `knowledge` 知识类 | `product_inquiry`、`refund_return` | `retrieve`（强制 RAG）→ `confidence_gate` → 证据够：`agent`（带证据）；证据弱：`fallback_reply` |
| `business` 业务数据类 | `logistics`、`order`、`after_sales` | 不检索、不过闸，直接 `agent` |
| `complaint` 投诉 | `complaint` | `complaint_reply`：固定安抚话术 + 建议选项 `["human", "ticket"]`，不进 Agent |
| `chitchat` 闲聊 | `chitchat` | `chitchat_reply`：固定话术，不调模型 |

- 退款退货：先检索政策再交给 Agent，Agent 仍可自己调订单 / 物流工具。
- 证据弱一律兜底、不进 Agent（用户 2026-11-17 确认维持原规则）。为减少「要实时数据的问题被分到知识类」，意图定义在 §11 里明确：**问商品价格 / 库存归 `order`**（Agent 调 `query_product`），**问某个具体订单的退款 / 退货进度归 `after_sales`**（Agent 调订单工具）；`refund_return` 只含退款退货政策与流程。误分流的少数情况按兜底处理并记入低置信度池。
- **店铺通用政策归 `product_inquiry`**（用户 2026-11-17 在验收后定）：运费 / 邮费、配送时效政策、支付方式、发票、保修等店铺政策问题，七类里原本没有会走知识库的归属，验收时发现 "How much is postage?" 被判成物流 / 订单、不再检索；用户选择把 `product_inquiry` 放宽为「商品与店铺政策咨询」。注意区分：**商品本身的价格 / 库存仍归 `order`**，运费等店铺政策归 `product_inquiry`。
- 意图识别失败（超时、非法 JSON、不在枚举内）：我的决定——按 `business` 处理（进 Agent，Agent 能追问；不会白跑检索，也不会把真问题当闲聊打发），日志记 `intent=unknown`。

## 5. 架构

### 5.1 热身：裸 Agent 循环

- 位置：`app/agent/bare_loop.py`（函数 `run_bare_agent(client, model, messages, tools, max_steps)`）+ 演示脚本 `scripts/ch05_bare_loop.py`。
- 只依赖 `openai` SDK（`AsyncOpenAI`，langchain-openai 的传递依赖，已在锁文件里），读同一套 `LLM_*` 配置。
- 工具：手写两份 JSON Schema（`query_order`、`query_logistics`），执行时直接调 `app/tools/mock_data.py` 的函数，不经 LangChain 工具与 registry。
- 循环：调 LLM → 有 `tool_calls` 就逐个执行、把结果作为 `role=tool` 消息追加 → 再调；没有就返回答案；超过 `max_steps` 停止。每一步打印（步号、调了什么工具、参数、结果摘要）。
- 不接入 API，只是学习产物；单测用假 client 验证循环逻辑。

### 5.2 主图

```
START → resolve_reference → classify_intent → route ─┬─ knowledge → retrieve → confidence_gate ─┬─ strong → agent ─┐
                                                     │                                          └─ weak → fallback_reply ─┤
                                                     ├─ business → agent ─────────────────────────────────────────────────┤
                                                     ├─ complaint → complaint_reply ───────────────────────────────────────┤
                                                     └─ chitchat → chitchat_reply ─────────────────────────────────────────┴→ log_turn → END
```

- `route` 是一个真实节点（把 `route` 写进 State、打日志），后面接条件边；这样「按意图分流」在日志和图里都可见。
- `agent` 是编译后的子图（§6），作为主图节点加入。
- 每个节点进入时打一行日志 `node=<name> conversation=<id>`，`log_turn` 再汇总一行（§9）。验收 1 靠 `node=retrieve` 那一行。

### 5.3 State

```python
class TurnState(TypedDict):
    # 跨轮持久（checkpointer 保存）
    messages: Annotated[list[AnyMessage], add_messages]   # 对话历史：Human / AI(含 tool_calls) / Tool
    # 每轮输入（API 每轮传入）
    conversation_id: int
    user_id: str
    user_message: str
    prev_ai_message: str             # 上一轮最后一条无 tool_calls 的助手回复文本（无则 ""），runner 从 checkpoint 取出传入，供意图识别用
    # 每轮产物（每轮入口重置为默认值，见下）
    resolved_message: str            # 指代消解结果（本章 = user_message）
    intent: str                      # 七类之一或 "unknown"
    route: str                       # knowledge | business | complaint | chitchat
    evidence: list[dict]             # 编号后的证据（Citation 字段），只有知识类有
    standard_question: str
    top_score: float | None
    gate: str | None                 # "strong" | "weak" | None（未过闸）
    human_options: list[str]         # 本轮建议的选项，⊆ ["human", "ticket"]
    ticket_draft: dict | None        # {"ticket_type", "description"}，human_options 含 ticket 时必有
    agent_steps: int
    agent_tokens: int
    stop_reason: str | None          # "answered" | "max_steps" | "token_budget"
    trace: Annotated[list[str], operator.add]  # 本轮走过的节点名
    turn_messages: list[AnyMessage]  # 本轮新增、要写进 MySQL 的消息
    low_confidence: list[dict]       # 本轮要写入低置信度池的行
```

- checkpointer 按 `thread_id = str(conversation_id)` 保存整份 State。因为每轮产物字段也会被持久化，**API 每轮调用图时必须把所有「每轮产物」字段显式传成默认值**（`trace` 带 reducer，需在入口节点前用一个特殊值清空——实现方式留给 builder，要求是：日志里的 trace 只含本轮节点）。
- `messages` 是 Agent 看到的历史来源；进 LLM 前用 ch01 `trim_history`（`HISTORY_TOKEN_BUDGET`）裁剪，再用 ch04 `neutralize_history` 去掉旧轮次的引用编号。
- MySQL `messages` 表继续每轮写一份（ch03 挖掘用），由 `log_turn` 统一写入（§9）。ch05 之前创建、没有 checkpoint 的旧会话不回灌历史（我的决定：前端「New chat」每次新建会话，旧会话续聊是边缘情况）。

### 5.4 Checkpointer

- 新依赖：`langgraph`、`langgraph-checkpoint-sqlite`（版本以 Context7 / PyPI 当前为准，写进 `pyproject.toml`）。
- 文件路径配置 `CHECKPOINT_DB_PATH=data/checkpoints.sqlite`（加入 `.gitignore`）。
- 在 FastAPI lifespan 里打开 `AsyncSqliteSaver`（异步上下文管理器），编译图一次，存到 app 级单例；关闭时退出上下文。

## 6. 主力 Agent（ReAct 子图）

### 6.1 结构（与裸循环对应）

```
agent_llm ──有 tool_calls 且未超限──▶ agent_tools ──▶ agent_llm
    │
    └─无 tool_calls / 已强制收尾──▶ END（回主图 → log_turn）
```

- `agent_llm`：拼消息 = Agent 系统提示词（§6.3）+ 裁剪后的历史 + （知识类）证据系统消息 + 本轮用户消息之后的本轮 AI/Tool 消息；调用 `ChatOpenAI.bind_tools(工具)`，流式输出。
- `agent_tools`：逐个执行最后一条 AIMessage 的 `tool_calls`：业务工具走 `ToolRegistry.execute`（`ToolContext` 带 `conversation_id`、`user_id`、session factory），`offer_human_options` 本地处理；结果作为 `ToolMessage` 追加。每次执行发 `tool` SSE 事件（running / done），沿用 ch02 前端展示。
- 非法 JSON 参数、未知工具：沿用 ch02 的错误载荷回填给模型（不抛异常），让模型自己纠正。

### 6.2 工具集

| 工具 | 来源 | 说明 |
|---|---|---|
| `query_order` | ch02 | 不改 |
| `query_logistics` | ch02 | 不改 |
| `query_product` | ch02 | 不改（价格 / 库存 / 目录） |
| `offer_human_options` | 本章，控制工具 | 参数 `options: list["human"\|"ticket"]`（1–2 个，去重）、`ticket_type: "after_sales"\|"complaint"\|"inquiry"`（含 ticket 时必填）、`summary: str`（1–300 字，问题概述，作为工单描述）。只写 State 的 `human_options` / `ticket_draft`，返回 `{"ok": true}`；不碰数据库 |

**不给 Agent 的工具**：`create_ticket`（只由前端按钮接口调用，§8）、`query_faq`（知识只能经过强制检索 + 置信度闸进入 Agent，避免误分流的政策问题绕过闸）。

### 6.3 Agent 系统提示词

新建 `app/prompts/agent.py`，从 ch04 `customer_service.py` 派生，保留：英文回复、不编造事实、权限边界（不承诺补偿 / 退款金额 / 到账日期 / 送达日期 / 库存）、跑题婉拒、安抚情绪、保密、长结果。改动：

- 删掉「每条消息最多一轮查询」——改为：需要时可以基于上一步结果继续查（例如先按手机号查到订单号，再查物流），但不要重复同一查询。
- 删掉 `query_faq` / `create_ticket` 相关规则。
- 缺信息就追问：查订单 / 物流需要订单号或手机号，都没有就先问，不调工具。
- 证据规则：若有「Knowledge evidence」系统消息，政策 / 商品知识只能来自其中条目，句末标 `[n]`；没有证据消息时不回答政策细节，也不打角标。
- `offer_human_options`：客户明确要求人工或工单、或工具查不到且需要人跟进时调用；调用后在回复里告诉客户可以用下方按钮选择，**不要声称已经转接或已经建单**。

证据系统消息：把 `evidence` 按 ch04 的首尾排布和编号格式列出（复用 `number_evidence` 的输出），连同 `standard_question`。

### 6.4 停止条件与 token 控制

- 配置：`AGENT_MAX_STEPS=5`（一次 `agent_llm` 调用算一步）、`AGENT_TOKEN_BUDGET=8000`（本轮所有 `agent_llm` 调用的 input + output token 之和）。
- token 计数优先用响应的 `usage_metadata`（需开启流式 usage），拿不到时用 `count_tokens_approximately` 估算（实现时用 Context7 核对 langchain-openai 流式 usage 的开关）。
- 进入 `agent_llm` 前：若 `agent_steps == AGENT_MAX_STEPS - 1` 或 `agent_tokens >= AGENT_TOKEN_BUDGET`，本次调用 `tool_choice="none"` 强制收尾作答，`stop_reason` 记 `max_steps` / `token_budget`；正常无工具调用结束记 `answered`。
- 强制收尾那次若模型仍返回 tool_calls：忽略，只取文本；文本为空则发 ch01 的上游错误。
- 每轮 ch02 的 `TOOL_MAX_CALLS_PER_TURN` 不再用于 Agent（由步数限制替代）。

## 7. 置信度闸

- 位置：`retrieve` 之后、`agent` 之前，只在知识类路径上。
- `retrieve`：`pipeline.run(resolved_message)`（默认 `hybrid_rerank`、改写开、闸开），把 `items` 用 `number_evidence` 编号写入 `evidence`，记 `standard_question`、`top_score`。检索后端故障（Milvus / reranker / 空库）：按 ch04 规则视为故障而不是证据弱——发 ch01 的上游错误事件、不入池。
- `confidence_gate`（最简版）：直接用 ch04 管道的判定——`status == "sufficient"`（top-1 rerank 分 ≥ `KB_RERANK_MIN_SCORE=0.05`，ch04 校准值）为 `strong`，否则 `weak`。
- `weak` → `fallback_reply`：固定兜底话术（§8）+ 往 `low_confidence` 加一行 `source="retrieval_low_conf"`、`reason` 沿用 ch04 `_low_conf_reason` 的格式；不进 Agent、不花生成调用。
- 业务数据类不经过这道闸。

## 8. 话术与转人工 / 建工单

### 8.1 固定话术（英文，常量放 `app/prompts/scripts.py`）

- 闲聊：`Hi! I'm {agent_name}, your shopping assistant at {shop_name}. I can help with orders, shipping, returns and product questions. What can I do for you?`
- 投诉安抚：`I'm really sorry about your experience, and I understand how frustrating this must be. You can talk to a human agent right away, or create a ticket so our team can look into it and follow up. Please choose an option below.`
- 证据弱兜底：`Sorry, I couldn't find reliable information to answer that, so I'd rather not guess. You can rephrase your question, or talk to a human agent or create a ticket using the options below.`

builder 可微调措辞，含义不变。兜底话术附带选项 `["human", "ticket"]`（`ticket_type="inquiry"`）——我的决定：证据弱时给用户一个可走的出口；仍然不自动执行。

### 8.2 选项的传递

- 后端不执行任何动作，只在本轮 SSE 流末尾（`done` 之前）发 `options` 事件：`{"options": ["human","ticket"]}`（子集，顺序固定 human 在前）。
- `ticket_draft` 存在 State 里，不发给前端：
  - 投诉：`ticket_type="complaint"`，`description` = 本轮用户原话（截断到 1000 字）。
  - 兜底：`ticket_type="inquiry"`，`description` = 本轮用户原话。
  - Agent：取 `offer_human_options` 的 `ticket_type` 和 `summary`。
- 下一轮开始时 `human_options` / `ticket_draft` 被重置——旧选项只对产生它的那一轮回复有效。

### 8.3 前端（`app/web/index.html`）

- 收到 `options` 事件：在该条助手回复下方渲染独立按钮，`human` → `Talk to a human`，`ticket` → `Create a ticket`。两个按钮互不绑定。
- 点 `Talk to a human`（纯前端模拟，不发请求）：按钮变为已选、禁用；插入系统提示 `You've been transferred to a human agent.`，约 1 秒后插入一条以 **Kitty** 署名的消息 `Hi, I'm Kitty from customer service. How can I help you today?`。之后用户继续发消息仍走原接口（本章不接真人系统）。
- 点 `Create a ticket`：弹确认（原生 `confirm()` 或页内小对话框，builder 定）`Create a support ticket for this conversation?`；确认后调 §8.4 接口，成功显示 `Ticket {ticket_no} created. Our team will follow up.`（`existing=true` 时显示 `You already have an open ticket: {ticket_no}.`），按钮变为已完成；失败显示错误、按钮恢复可点。取消则什么都不做。
- 用户哪个都不点、直接发新消息：正常对话；发出新消息时，之前所有未点的选项按钮置为禁用（旧选项已过期，见 8.2）。

### 8.4 建工单接口

- `POST /api/conversations/{conversation_id}/tickets`，请求体 `{"user_id": "..."}`。
- 校验会话归属（复用 `ConversationRepository.get_owned`，不属于 → 404）。
- 从 checkpointer 读该会话当前 State：`human_options` 不含 `ticket` 或无 `ticket_draft` → 409 `No ticket option is available for this conversation.`（防止前端伪造或点过期按钮）。
- 通过 `ToolRegistry.execute` 调 ch02 的 `create_ticket`（`ticket_type`、`description` 来自 `ticket_draft`），沿用其「同会话同类型已有待处理工单则返回已有」和每日上限逻辑；返回 `{"ticket_no", "ticket_type", "existing"}`；工具返回 `ok=false` → 422 带其错误信息；数据库不可用 → 503。
- 建单成功后：往 checkpointer State 的 `messages` 追加一条 `AIMessage("A support ticket {ticket_no} has been created for this conversation.")`（`aupdate_state`），并写入 MySQL `messages`，让后续对话里 Agent 知道已建单。
- 「转人工」按钮不改 `conversations.status`（纯前端模拟，不落库）。「建工单」沿用 ch02 `create_ticket` 的原有行为：`TicketRepository.create` 在同一事务里把会话标为 `escalated`（ch02 测试已断言；该状态不拦截后续聊天）。本章不改这一行为。

## 9. 日志记录节点 `log_turn`

- 所有分支汇入。职责：
  1. 一次事务写 MySQL：`append_turn(conversation_id, turn_messages, low_confidence=...)`（本轮 Human + 本轮 AI/Tool 消息 + 最终 AI 回复；固定话术也作为 AIMessage 写入）。
  2. 打一行汇总日志（INFO，logger `app.graph`）：`turn conversation=<id> intent=<..> route=<..> trace=<a>b>c> gate=<..> top_score=<..> agent_steps=<..> agent_tokens=<..> stop_reason=<..> tools=<name,name> options=<..> latency_ms=<..>`。不打印用户原文和工具结果（可能含手机号，沿用 ch02 原则）。
- 流在 `log_turn` 写库成功后才发 `done`；任一节点异常 → `error` 事件，本轮不写 MySQL（与 ch01 一致：中断的轮次不留历史）。checkpoint 在异常时的处理：本轮不应留下半截 messages——builder 需保证失败轮次不污染下一轮的 `messages`（可用 Context7 核对 LangGraph 异常时的 checkpoint 行为再定实现）。

## 10. 流式输出（SSE 契约）

沿用 ch01–04 的事件，新增 `options`：

| 事件 | 何时 |
|---|---|
| `conversation` | 流开始 |
| `message`（`delta`） | Agent 文本逐 token；固定话术一次性发一个 delta |
| `tool` | Agent 每个工具调用的 running / done（`offer_human_options` 也发，前端已有的展示即可） |
| `citations` | 知识类且 Agent 作答后，列出全部证据编号（同 ch04 格式） |
| `options` | 本轮有建议选项时，`done` 之前 |
| `done` / `error` | 结束 |

- 只把 `agent_llm` 节点的 LLM token 流给前端；意图识别、改写等内部 LLM 调用的 token 不得泄漏到 `message` 事件（用 LangGraph 的消息流元数据按节点 / tag 过滤，实现时 Context7 核对 `stream_mode` 用法）。
- Agent 多步时，中间步骤的前置文本（如果模型在调工具前说了话）也照常流出，步骤之间插 `\n\n`（同 ch02 的分隔约定，不写库）。

## 11. 意图识别与指代消解（最简版）

- `resolve_reference`：`resolved_message = user_message`，原样透传，留接口给下一步。
- `classify_intent`：一个简单 prompt（`app/prompts/intent.py`），输入本轮消息 + 上一条助手回复 `prev_ai_message`（只看这一条，不看更早历史；用户 2026-11-17 选定，用来接住「Agent 追问 → 用户只回 1001 / 一个手机号」这种短回答），用 `with_structured_output`（沿用 `LLM_STRUCTURED_OUTPUT_METHOD`）输出 JSON `{"intent": "<七类之一>"}`，`temperature=0`，超时 `INTENT_TIMEOUT_SECONDS=8`。prompt 里给每类一句定义和 1–2 个例子，说明「物流 = 某个包裹 / 订单的发货与追踪；订单 = 订单状态 / 内容 / 金额，以及商品价格、库存；售后 = 已收货后的维修 / 换货 / 质量问题，以及某个具体订单的退款 / 退货进度；退款退货 = 退款退货政策与流程；商品咨询 = 商品规格 / 用法 / 兼容 / 保养 / 出行，以及店铺通用政策（运费、配送时效政策、支付方式、发票、保修）——不含商品价格库存」；并说明「若上一条助手回复在追问订单号 / 手机号等信息，用户的简短回答归入那次追问所属的意图」。
- 验证（替代 TDD）：新建 `evals/intent_cases.jsonl`，每类 ≥10 条、共 ≥70 条，英文为主、约 20% 中文（含验收用例原句），另含 ≥8 条带 `prev_ai_message` 的追问短回答样例、≥4 条商品价格 / 库存样例（期望 `order`）、≥3 条具体订单退款进度样例（期望 `after_sales`）、≥6 条店铺通用政策样例（运费 / 支付 / 发票 / 保修 / 配送时效，期望 `product_inquiry`），`make eval-intent` 跑准确率和混淆矩阵，报告写 `evals/reports/intent-*.md`。目标：总体准确率 ≥ 90%，`complaint` 与 `chitchat` 两类召回 = 100%（这两类误判代价最大：前者用户被晾着，后者白花或漏答）。达不到就改 prompt 重跑，并在 dev-notes 记录。

## 12. 配置新增（`.env.example` 第 5 章段落）

`CHECKPOINT_DB_PATH`、`AGENT_MAX_STEPS=5`、`AGENT_TOKEN_BUDGET=8000`、`INTENT_TIMEOUT_SECONDS=8`。

## 13. 测试与验证

- 单测（fake LLM / fake pipeline / sqlite 内存库，沿用 `tests/fakes.py` 风格）：
  - 裸循环：无工具直接收敛；一次工具后收敛；超步数停止。
  - 分流：七类意图各自走到预期出口；`unknown` 走 business；第二轮调用时 `prev_ai_message` 为上一轮最后的助手回复。
  - 闸：sufficient → agent；low_confidence → fallback 且产生低置信度行；检索故障 → error 且不入池。
  - Agent：一次工具收敛；两步（订单 → 物流）；`max_steps` 与 `token_budget` 强制收尾；`offer_human_options` 写 State 不写库；Agent 工具集不含 `create_ticket` / `query_faq`。
  - 投诉 / 闲聊：零模型调用（fake model 断言未被调用，意图识别除外）、正确选项。
  - checkpointer：同一 `conversation_id` 第二轮能看到第一轮 messages；每轮产物被重置；失败轮次不污染历史。
  - 建工单接口：无选项 409、非本人 404、成功写 tickets、重复返回 existing。
  - SSE：`options` 事件在 `done` 前；内部 LLM token 不出现在 `message` 事件里。
- 评估：`make eval-intent`（§11）。
- 端到端演示：`scripts/demo.ps1` 增加 ch05 五条验收调用（真实上游 + MySQL + Milvus + GPU），输出存 `dev-notes/ch05-demo-output.txt`；前端两个按钮用浏览器实测并截图。

## 14. 留给 builder 的

- 文件划分（建议 `app/graph/` 放 state、nodes、agent 子图、build；`app/agent/bare_loop.py` 放热身）、函数命名。
- 每轮重置 `trace` 等字段的具体手法、失败轮次的 checkpoint 处理手法（满足 §5.3 / §9 的要求即可）。
- 证据系统消息的具体排版（沿用 ch04 编号与首尾排布）。
- 前端确认框的样式。
- 固定话术的措辞微调。
