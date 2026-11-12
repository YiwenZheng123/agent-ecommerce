# Ch02 电商智能客服：Function Calling 数据查询 — 设计 Spec

- 日期：2026-11-11
- 前置：Ch01 纯对话（`docs/superpowers/specs/2026-11-11-ch01-pure-chat-design.md`）已交付并合入 main
- 开发记录：`dev-notes/ch02.md`

## 1. 目标与验收

在现有 SSE 聊天里加入 Function Calling：模型选工具 → 执行 → 结果回灌 → 收敛成最终回答，最终回答仍逐 token 流式输出；工具执行期间推送状态帧；对话（含工具调用）落库；聊天页气泡显示工具标记。

**只做单轮**：一轮对话最多一次「选工具 → 执行」，不做 Agent Loop，不做向量检索 / RAG。

验收（以英文提问，下列为语义）：

1. 问「订单 1001 的物流到哪了」→ 页面出现工具标记，回答基于工具结果。
2. 问「退货政策是什么」→ `query_faq` 命中。
3. 问「邮费是多少」→ 关键词 LIKE 查不到（预期行为），记录漏召回，作为 ch03 升级依据。

## 2. 技术选型（定死，矛盾时停下来问用户）

| 项 | 选型 |
|---|---|
| Web | FastAPI（沿用 Ch01，原生 `fastapi.sse`） |
| ORM | SQLAlchemy 2.0 async |
| MySQL 驱动 | aiomysql |
| 数据库 | MySQL 8.4，Docker 运行，utf8mb4 |
| 单测数据库 | SQLite（aiosqlite） |
| 工具 | LangChain `@tool` + `bind_tools`，结果以 `ToolMessage` 回灌 |
| LLM | 沿用 Ch01 `ChatOpenAI`（当前 deepseek-v4-flash，思考模式关闭） |

使用任何库 / API 前先查 Context7 最新文档（SQLAlchemy async、aiomysql、LangChain tool / `bind_tools` / `tool_call_chunks`、MySQL Docker 镜像初始化）。

## 3. 语言约定（沿用 Ch01）

- 对话、Prompt、工具 docstring、工具返回的 JSON 文案、评估集、UI、接口报错：全英文。
- 数据库里的 ENUM 值保持用户 DDL 的中文，在工具 / 接口层映射成英文（见 5.2）。
- spec / plan / dev-notes：中文。

## 4. 架构

### 4.1 目录（在 Ch01 分层上扩展）

```
app/
  api/routes/        chat.py（改）、health.py、extract.py
  core/              config.py（加配置）、llm.py、sse.py（加帧）
  db/                engine.py（async engine / session factory）、models.py（ORM，镜像 DDL）
  repositories/      conversations.py、messages.py、faq.py、tickets.py
  tools/
    registry.py      ToolRegistry、ToolContext、ToolResult、执行策略
    definitions/     order.py、product.py、logistics.py、faq.py、ticket.py
    mock_data.py     订单 / 商品 / 物流 mock 数据源
  memory/            trimming.py（保留）；store.py 中的 InMemorySessionStore 退役
  prompts/           customer_service.py（改）、extraction.py
  schemas/           chat.py（改）、extraction.py
  services/          chat_service.py（重写为单轮编排）、extract_service.py
  web/index.html     （后端完成后按 Vibe Coding 改）
db/init/
  01_schema.sql      用户提供的 DDL，原样
  02_seed.sql        FAQ 种子数据
docker-compose.yml   mysql:8.4，挂载 db/init 到 /docker-entrypoint-initdb.d/
```

依赖方向保持单向：`api → services → tools / repositories → db`。

### 4.2 配置（`.env` 新增）

| 变量 | 默认 | 含义 |
|---|---|---|
| `DATABASE_URL` | `mysql+aiomysql://cs:cs@127.0.0.1:3307/customer_service?charset=utf8mb4` | 异步数据库连接串 |
| `TOOL_TIMEOUT_SECONDS` | `5` | 单次工具执行超时 |
| `TOOL_MAX_RETRIES` | `2` | 超时 / 瞬时错误的重试次数 |
| `TOOL_MAX_RESULTS` | `10` | 列表类工具单次最多返回条数 |
| `TOOL_MAX_CALLS_PER_TURN` | `3` | 一轮最多执行的工具调用数 |

`.env.example` 与 README 同步更新。`.env` 只追加、不读取、不提交。

### 4.3 Makefile 新增

- `db-up`：`docker compose up -d mysql`
- `db-reset`：`docker compose down -v` 后重新 `up`（重新执行 init 脚本）
- `test-mysql`：`uv run pytest -m mysql`

## 5. 数据库

### 5.1 表结构

DDL 以用户提供的 `db/init/01_schema.sql` 为准（conversations、messages、faq、tickets 四张表，InnoDB utf8mb4，先建 conversations）。订单、商品、物流不建表，走工具内 mock。faq 表从 ch03 起转向量库后只作原始录入。

SQLAlchemy 模型逐字段镜像 DDL。BIGINT UNSIGNED 主键在 SQLite 下用 `BigInteger().with_variant(Integer, "sqlite")`，保证单测 `create_all` 能自增。

### 5.2 中文 ENUM ↔ 英文映射

| 表.字段 | 库内值 | 工具 / 接口层 |
|---|---|---|
| conversations.status | 进行中 / 已转人工 / 已结束 | in_progress / escalated / closed |
| tickets.ticket_type | 售后 / 投诉 / 咨询 | after_sales / complaint / inquiry |
| tickets.status | 待处理 / 已处理 | pending / resolved |

映射集中在一处（repositories 层），工具与接口只见英文。

### 5.3 生命周期规则

- 会话：首条消息时创建，`user_id` 来自页面，状态「进行中」，立即提交。
- 建工单时会话状态改为「已转人工」。
- 工单号：`T` + `yyyymmdd` + 3 位当日序号（如 `T20261111001`）。在事务里取当日最大号 +1，主键冲突重试一次。已知限制：每日上限 999 张。
- 保留两张表的 `updated_at`。

### 5.4 FAQ 种子数据

约 12 条英文 FAQ，覆盖退货、退款、换货、保修、支付方式、发票、订单修改 / 取消、配送时效等分类。运费条目刻意写成「Delivery charges」，避开 `shipping` / `postage` 字样，用于验收 3。

## 6. 工具层

### 6.1 Registry 与执行策略

- 每个工具用 `@tool` 定义，Pydantic `args_schema`，英文 docstring 写清用途与边界。
- `conversation_id`、数据库 session factory 通过注入参数传入，对模型隐藏（不出现在 schema 里）。
- `ToolRegistry`：
  - `register(tool)`；`bind_schemas()` 给 `bind_tools` 用；
  - `execute(tool_call, context) -> ToolResult{call_id, name, ok, content}`，`content` 是回灌给模型的 JSON 字符串。
- 执行策略：

| 情况 | 处理 |
|---|---|
| 未知工具 | `{"ok": false, "error": "Unknown tool"}` |
| 参数校验失败 | 英文错误说明，不重试 |
| 超时（`asyncio.wait_for`） | 退避重试，最多 `TOOL_MAX_RETRIES` 次，仍失败返回超时错误 |
| 瞬时错误（DB 连接类） | 同上退避重试 |
| 其他异常 | 日志只记异常类名，返回通用英文错误 |

- 工具只返回英文 JSON，库内中文值经 5.2 映射。

### 6.2 结果条数上限（列表类工具：`query_product`、`query_faq`）

- 查询取 `TOOL_MAX_RESULTS + 1` 条（FAQ 用 `LIMIT 11`，mock 先生成全集再切片）用于判断是否超过 10 条。
- 返回：

```json
{"ok": true, "items": [...最多 10 条...], "truncated": true,
 "hint": "More than 10 results. Ask the user to narrow down (e.g. add a category or a more specific keyword)."}
```

- 不超过 10 条时 `truncated: false`，无 `hint`。
- Prompt 规则：看到 `truncated: true`，先展示已有结果，再主动引导用户缩小范围。

### 6.3 五个工具

**`query_order(order_id?, phone?)`**
- `order_id`：4–12 位数字；`phone`：7–15 位数字，可带前导 `+`。至少给一个，否则校验失败。
- 手机号先规范化：去掉空格、`-`、括号；`+86` / `86` 开头且剩余 11 位时去掉国家码（`+86 138-0000-1001` → `13800001001`）。
- 一个订单只有一个订单号、一个手机号，两者都指向同一笔订单，结果永远是单笔订单，不受条数上限影响。
- 只给其一：返回该订单。两者都给：必须属于同一订单，否则返回 `No matching order found`（不暴露订单号存在）。
- 返回字段：`order_id`、脱敏 `phone`（如 `138****1001`）、状态、商品、金额、下单时间。

**`query_logistics(order_id)`**
- 与 `query_order` 共用同一 mock 数据源和种子，物流与订单信息一致。

**`query_product(keyword?, category?)`**
- 至少给一个。`category` 为固定枚举：`electronics`、`apparel`、`home`、`beauty`、`sports`、`books`。
- 从固定 mock 目录中筛选（见 6.4），同输入同结果；受 6.2 上限约束。

**`query_faq(keyword)`**
- `keyword`：1–3 个英文单词（模型从用户问题中提取英文关键词）。
- 对 question 和 answer 做 `LIKE %kw%`，受 6.2 上限约束；无结果返回 `No FAQ matched`。

**`create_ticket(description, ticket_type)`**
- `ticket_type` ∈ `after_sales` / `complaint` / `inquiry`。
- docstring 限定：仅在用户明确要求人工或要求建工单时调用。
- 写入 tickets，会话状态改为「已转人工」。
- 去重：同一会话已有同类型「待处理」工单时，直接返回该工单并带 `existing: true`，因此重试安全。

### 6.4 Mock 数据

- 内置订单清单 1001–1020，每单绑定一个手机号（1001 ↔ 13800001001，依此类推，即 `1380000` + 订单号）。清单外的订单号 / 手机号一律「未找到」。
- 订单状态、商品、金额、物流节点随机生成，但以订单号为种子固定，同一订单每次查询结果相同。
- 商品：固定商品目录（名称、描述、分类写死，价格和库存以商品 id 为种子生成）。`electronics` 14 个（用于演示超过 10 条的引导），其余分类各 4–6 个。keyword 对名称和描述做不区分大小写的子串匹配，category 精确过滤，两者都给时取交集。

### 6.5 隐私

- 手机号在工具结果中脱敏，日志中不出现手机号、不出现工具参数原文，只记工具名和错误类名。

## 7. 聊天主链路

### 7.1 请求格式（破坏 Ch01 接口）

`POST /api/chat/stream`，请求体：

```json
{"conversation_id": null, "user_id": "u-123", "message": "Where is my order 1001?"}
```

- `conversation_id: int | null`；`user_id: str (1–64)`；`message: str`（去空白后 1–4000）。
- `conversation_id` 为空：新建会话并提交。
- `conversation_id` 不存在或不属于该 `user_id`：在推流前返回 HTTP 404。
- Ch01 的 `session_id` 字段移除；demo 脚本、payload、测试同步改。

### 7.2 单轮编排

1. 从 `messages` 表重建历史：user → `HumanMessage`；assistant → `AIMessage`（带 `tool_calls`）；tool → `ToolMessage`（带 `tool_call_id`）。按 `HISTORY_TOKEN_BUDGET` 裁剪，`start_on="human"`，不会留下开头孤立的 tool 消息。
2. **第一次调用**：`model.bind_tools(registry.bind_schemas())` 流式调用。文字片段立即以 delta 推送；chunk 累加合并 `tool_call_chunks` 为完整 `tool_calls`。
3. 无工具调用：本轮结束。
4. 有工具调用：按顺序逐个经 registry 执行，每个推「running」和「done」状态帧。超出 `TOOL_MAX_CALLS_PER_TURN` 的调用直接返回错误结果 `Too many tool calls in one turn`。所有结果以 `ToolMessage` 回灌。
5. **第二次调用**：绑定同一组工具但设 `tool_choice="none"`，流式输出最终回答；即使响应里仍带工具调用也一律忽略（不执行、不落库），保证单轮。（实施中修订：最初设计为「不绑定工具」，实测 DeepSeek 在历史里有工具调用、本次却没有工具定义时，会把自己的工具调用语法当正文输出，5 次里出现 2 次。）
6. 第二次调用没有任何文字时视为失败（沿用 Ch01 `EmptyReplyError` 规则）；最终文字里出现模型的工具调用标记（如 DeepSeek 的 `DSML` / `<｜`）也视为失败，不推给用户、不落库。
7. 第一次调用有前置文字且执行了工具时，在最终回答的第一个片段前推送一个 `"\n\n"` delta 作为分隔（只推流，不落库）。

### 7.3 SSE 帧

| 帧 | 内容 | 说明 |
|---|---|---|
| `event: conversation` | `{"conversation_id": 42}` | 永远是第一帧 |
| `data:` | `{"delta": "..."}` | 文字片段 |
| `event: tool` | `{"call_id", "name", "status": "running" \| "done", "ok"}` | `ok` 仅在 done 时有值 |
| `event: done` | `{"conversation_id": 42}` | 成功结束 |
| `event: error` | `{"error": "..."}` | 沿用 Ch01 的 `error` 键；通用英文提示，细节只进日志 |

### 7.4 落库

- 一轮成功结束后，在同一事务里写入：用户消息；带 `tool_calls` JSON 和前置文字的 assistant 消息；每个工具结果一条 tool 消息（带 `tool_call_id`）；最终 assistant 消息。无工具调用时只写用户消息和最终回答。
- 一轮失败则本轮消息一条都不写（沿用 Ch01 规则）。
- 已知限制：工单在工具内单独事务提交，第二次调用失败时工单已存在。去重规则保证用户重试不会重复建单。

### 7.5 Prompt 改动（英文撰写）

去掉「You currently have no tools」一句，新增规则：

- 订单、物流、商品、政策事实必须查工具，不得编造。
- 查订单 / 物流时用户没给订单号或手机号，先询问。
- 仅当用户明确要求人工或工单时才建工单。
- 结果 `truncated` 时，先展示已有结果，再引导用户缩小范围。
- FAQ 无结果时，说明没找到相关政策，并主动提出可以建工单。
- 运费、退货、退款、支付、发票、保修这类店铺政策问题，先用英文关键词查 FAQ，查过之后才追问；索要订单号 / 手机号只适用于具体订单的问题。（实施中补充：未加此条时「postage」只有 1/5 会调用 FAQ。）
- 每条消息最多一轮查询；查不到就基于这个结果回答，不再重复查询。

## 8. 错误处理

| 场景 | 行为 |
|---|---|
| 会话不存在 / 不属于该用户 | HTTP 404，推流前返回 |
| 工具失败 | 错误结果回灌给模型，由模型向用户解释，流不中断 |
| 上游模型失败 / 空回复 | `event: error`，本轮不落库 |
| 数据库不可用 | 推流前失败返回 HTTP 503；推流中失败发 `event: error` |

## 9. 测试与评估

### 9.1 单元测试（TDD，SQLite，不调真实上游）

- registry：未知工具、参数校验失败、超时、重试、通用报错。
- 工具：mock 确定性；1001–1020 与手机号对应、两者都给但不匹配；10 条上限与 `truncated`；FAQ LIKE 匹配；工单号序号；工单去重与会话状态变更。
- 仓储：ENUM 映射；从 messages 重建历史。
- 聊天服务：扩展 `ScriptedChatModel`，支持吐出 tool_call 片段；覆盖无工具、单工具、多工具、超出调用上限、工具失败、第二次调用失败不落库。
- 接口：SSE 帧顺序、两种 404。

### 9.2 MySQL 集成测试

打 `mysql` 标记，Docker 连不上时自动跳过。覆盖 init 脚本建表、中文 ENUM 读写一致、工单号生成。

### 9.3 评估集（prompt 行为，代替 TDD）

- `evals/tool_cases.jsonl`，约 15 条英文用例，标注期望工具与关键参数：按订单号问物流 → `query_logistics`；按手机号查订单 → `query_order`；按分类查商品；退货政策 → `query_faq`；闲聊 → 不调工具；仅抱怨未要求 → 不建工单；明确要求 → `create_ticket`。
- 通过标准：工具选择准确率 ≥ 0.9。
- 「邮费」用例跑 5 次，记录漏召回率，不作为通过标准，写入 dev-notes 作为 ch03 依据。

### 9.4 Demo

`scripts/demo.ps1` 改为跑三条验收语句（新请求格式），输出带工具帧的 SSE 原文。

## 10. 聊天页（后端完成后，Vibe Coding）

- 保存 `conversation_id` 与 `user_id`；New chat 清空 `conversation_id`。
- 处理 `conversation` / `tool` 帧：气泡上显示工具标记和执行状态。
- 不走 brainstorm / TDD / code review，按「我描述效果你改」迭代。

## 11. 范围外

- Agent Loop / 多轮工具调用
- 向量检索 / RAG（ch03）
- 订单、商品、物流真实表
- 鉴权与真实用户体系（`user_id` 由页面生成）
- 数据库迁移工具（DDL 文件即权威）
