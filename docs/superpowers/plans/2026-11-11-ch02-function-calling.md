# Ch02 Function Calling 数据查询 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在现有 SSE 聊天里加入单轮 Function Calling（5 个工具 + MySQL 落库），最终回答仍逐 token 流式输出。

**Architecture:** 新增 `app/db`（async engine + ORM 镜像 DDL）、`app/repositories`（中文 ENUM ↔ 英文映射集中在这里）、`app/tools`（registry + 5 个 `@tool`）。`ChatService` 重写为手写单轮编排：`bind_tools` 首调 → registry 执行 → 不绑工具二调流式收敛 → 一个事务落库。路由用依赖在推流前解析会话（404 / 503）。

**Tech Stack:** FastAPI 0.162 原生 SSE；SQLAlchemy 2.0 async + aiomysql（MySQL 8.4 Docker）；aiosqlite（单测 / 评估）；langchain-core 1.8 `@tool` + `InjectedToolArg` + `bind_tools`；langchain-openai 1.7。

**Spec:** `docs/superpowers/specs/2026-11-11-ch02-function-calling-design.md`

## Global Constraints

- 对话、Prompt、工具 docstring、工具返回 JSON、评估集、UI、接口报错：全英文。库内 ENUM 保持中文。
- 技术栈定死；矛盾或不可行时停下来问用户，不自行替换。
- 用任何库 / API 前查 Context7（已核对：`async_sessionmaker(engine, expire_on_commit=False)`；`mysql+aiomysql://...?charset=utf8mb4`；`@tool(args_schema=...)` 中 `Annotated[Any, InjectedToolArg]` 字段对模型隐藏、`ainvoke` 时可传入；`AIMessageChunk` 相加合并 `tool_call_chunks` 为 `tool_calls`；FastAPI 依赖抛 `HTTPException` 时在 SSE 推流前返回状态码）。
- `.env`：永不打开、打印、移动、改名、提交；只允许追加行。
- 不用 Git Bash 里的 `python`；一律 `uv run python` 或 Edit 工具。
- 每个任务结束在 `dev-notes/ch02.md` 追加一节（用户原话 / 关键产出 / 纠偏 / 翻车返工）。
- 配置默认值：`DATABASE_URL=mysql+aiomysql://cs:cs@127.0.0.1:3307/customer_service?charset=utf8mb4`，`TOOL_TIMEOUT_SECONDS=5`，`TOOL_MAX_RETRIES=2`，`TOOL_MAX_RESULTS=10`，`TOOL_MAX_CALLS_PER_TURN=3`。
- 工单号格式 `T` + `yyyymmdd` + 3 位序号；每日上限 999。
- Mock 订单 1001–1020，手机号 = `"1380000" + order_id`。
- 提交信息结尾：`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`。在分支 `feat/ch02-function-calling` 上开发。

## Review Focus

1. **模型吐出的工具参数不是合法 JSON**（落进 `invalid_tool_calls`）→ 不应崩溃：回灌一条 `Invalid tool arguments` 错误结果，模型照常收敛。测试在 Task 7。
2. **客户端中途断开 / 生成器被提前关闭** → 本轮消息一条不写（工单除外）。测试在 Task 7。
3. **同一天并发建单撞号** → 主键冲突重试一次后成功。测试在 Task 3。
4. **用户输入带格式的手机号**（`+86 138-0000-1001`、`(138) 0000 1001`）→ 能查到同一订单。测试在 Task 5。
5. **历史很长、裁剪切掉了带 tool_calls 的 AI 消息** → 裁剪后第一条一定是 Human，不留孤立 ToolMessage，上游不报 400。测试在 Task 3。

---

### Task 1: 依赖、配置与 Docker MySQL

**Files:**
- Modify: `pyproject.toml`（依赖 + pytest marker）
- Modify: `app/core/config.py`
- Modify: `.env.example`、`Makefile`
- Create: `docker-compose.yml`、`db/init/01_schema.sql`、`db/init/02_seed.sql`
- Test: `tests/core/test_config.py`

**Interfaces:**
- Produces: `Settings.database_url: str`、`tool_timeout_seconds: float (gt=0)`、`tool_max_retries: int (ge=0)`、`tool_max_results: int (ge=1)`、`tool_max_calls_per_turn: int (ge=1)`，默认值见 Global Constraints。

- [ ] **Step 1: 建分支** `git checkout -b feat/ch02-function-calling`
- [ ] **Step 2: 加依赖**：`uv add "sqlalchemy[asyncio]>=2.0" aiomysql`；`uv add --dev aiosqlite`。（aiosqlite 放 dev：单测和评估用，`uv run` 默认带 dev 组。）
- [ ] **Step 3: 写失败测试** `test_tool_and_db_defaults`：清空相关 env 后 `Settings(llm_api_key="k", _env_file=None)` 的五个新字段等于默认值；`test_tool_settings_validation`：`TOOL_MAX_RESULTS=0` 抛 `ValidationError`。
- [ ] **Step 4: 运行** `uv run pytest tests/core/test_config.py -v`，预期 FAIL（字段不存在）。
- [ ] **Step 5: 在 `Settings` 加五个字段**，运行同一命令预期 PASS。
- [ ] **Step 6: DDL 与种子**
  - `db/init/01_schema.sql`：首行 `SET NAMES utf8mb4;`，其后为用户提供的 DDL 原文（四张表，先 conversations）。首行是为了让 initdb 的 mysql 客户端按 utf8mb4 解析中文 ENUM 和注释。
  - `db/init/02_seed.sql`：首行 `SET NAMES utf8mb4;`，12 条 `INSERT INTO faq (question, answer, category) VALUES (...);`，每条一行、只用单引号字符串、不用 MySQL 专有语法（评估和测试会在 SQLite 上执行这个文件）。分类与内容覆盖：退货政策（含 "return" 一词，30 天）、退款时效、换货、保修、支付方式、发票、修改订单、取消订单、配送时效、国际配送、礼品卡、运费条目。运费条目问题写 `What are the delivery charges?`，问答全文不得出现 `shipping`、`postage`、`fee`。
- [ ] **Step 7: `docker-compose.yml`**：服务 `mysql`，镜像 `mysql:8.4`，端口 `3306:3306`，环境 `MYSQL_ROOT_PASSWORD=root`、`MYSQL_DATABASE=customer_service`、`MYSQL_USER=cs`、`MYSQL_PASSWORD=cs`，`command: --character-set-server=utf8mb4 --collation-server=utf8mb4_0900_ai_ci`，挂载 `./db/init:/docker-entrypoint-initdb.d:ro`，命名卷 `mysql-data`，healthcheck `mysqladmin ping -h 127.0.0.1 -uroot -proot`。
- [ ] **Step 8: Makefile** 新增目标（同时更新 `.PHONY` 和 `help`）：`db-up: docker compose up -d --wait mysql`；`db-reset: docker compose down -v` 然后 `docker compose up -d --wait mysql`；`test-mysql: uv run pytest -m mysql`。
- [ ] **Step 9: `.env.example`** 追加五个新变量及注释。`pyproject.toml` 的 pytest 配置加 `markers = ["mysql: needs the Docker MySQL from `make db-up`"]`。
- [ ] **Step 10: 验证** `uv run pytest` 全绿（59 + 新增）。若 Docker Desktop 已启动：`make db-up` 后 `docker compose exec mysql mysql -ucs -pcs customer_service -e "SELECT COUNT(*) FROM faq"` 输出 12；未启动则记入 dev-notes，留给 Task 10。
- [ ] **Step 11: 提交** `feat: add database settings, docker mysql and schema files`

---

### Task 2: DB 层（engine + ORM 模型 + ENUM 映射）

**Files:**
- Create: `app/db/__init__.py`、`app/db/engine.py`、`app/db/models.py`、`app/db/enums.py`
- Create: `tests/conftest.py`、`tests/db/__init__.py`、`tests/db/test_models.py`

**Interfaces:**
- Produces:
  - `app/db/engine.py`：`create_engine_from_url(url: str) -> AsyncEngine`；`make_session_factory(engine) -> async_sessionmaker[AsyncSession]`（`expire_on_commit=False`）；`load_sql_file(conn: AsyncConnection, path: Path) -> None`（按 `;` 行尾切分，跳过 `SET NAMES` 与空语句，逐条 `text()` 执行）。
  - `app/db/models.py`：`Base(DeclarativeBase)`；`Conversation`、`Message`、`Faq`、`Ticket`，字段名与 DDL 一致。主键类型 `BigInteger().with_variant(mysql.BIGINT(unsigned=True), "mysql").with_variant(Integer, "sqlite")`。`created_at` / `updated_at` 用 `server_default=func.now()`，`updated_at` 加 `onupdate=func.now()`。ENUM 列用 `sqlalchemy.Enum(*中文值, native_enum=True)`；`tool_calls` 用 `JSON`。
  - `app/db/enums.py`：`ConversationStatus`、`TicketType`、`TicketStatus` 三个 `StrEnum`（英文值），各自 `to_db() -> str` 和类方法 `from_db(value: str)`；对应表见 spec 5.2。
  - `tests/conftest.py` fixture：`session_factory`（`sqlite+aiosqlite://` + `StaticPool`，`create_all`，yield factory，结束 dispose）；`seeded_session_factory`（在前者基础上 `load_sql_file(conn, Path("db/init/02_seed.sql"))`）。

- [ ] **Step 1: 写失败测试**（`tests/db/test_models.py`）
  - `test_enum_round_trip`：每个 StrEnum 成员 `from_db(m.to_db()) == m`；`TicketType.after_sales.to_db() == "售后"`、`ConversationStatus.escalated.to_db() == "已转人工"`。
  - `test_create_all_and_autoincrement`：插入两条 `Conversation(user_id="u1")`，id 为 1、2，status 默认 `"进行中"`，`created_at` 非空。
  - `test_message_tool_calls_json`：存 `tool_calls=[{"id": "c1", "name": "query_order", "args": {"order_id": "1001"}}]` 读回相等。
  - `test_seed_sql_loads_on_sqlite`：`seeded_session_factory` 中 faq 行数为 12；存在含 "return" 的 question；全部行 question+answer 小写后不含 `shipping`、`postage`。
- [ ] **Step 2: 运行** `uv run pytest tests/db -v`，预期 FAIL（模块不存在）。
- [ ] **Step 3: 实现** 上述三个模块与 conftest fixture。
- [ ] **Step 4: 运行** `uv run pytest tests/db -v` 预期 PASS；`uv run pytest` 全绿。
- [ ] **Step 5: 提交** `feat: add async db layer mirroring the ch02 DDL`

---

### Task 3: Repositories

**Files:**
- Create: `app/repositories/__init__.py`、`conversations.py`、`messages.py`、`faq.py`、`tickets.py`
- Test: `tests/repositories/__init__.py`、`test_conversations.py`、`test_messages.py`、`test_faq.py`、`test_tickets.py`

**Interfaces:**
- Consumes: Task 2 的模型、`async_sessionmaker`、StrEnum。
- Produces（每个仓储构造参数都是 `session_factory: async_sessionmaker[AsyncSession]`，每个方法自开 session）：
  - `ConversationRepository.create(user_id: str) -> int`；`.get_owned(conversation_id: int, user_id: str) -> int | None`（id 存在且 user_id 相同才返回）；`.get_status(conversation_id) -> ConversationStatus`。
  - `MessageRepository.append_turn(conversation_id: int, messages: Sequence[BaseMessage]) -> None`：一个事务写入。`HumanMessage → role="user"`；`AIMessage → role="assistant"`，`content` 为空串时存 `NULL`，`tool_calls` 存 `[{"id","name","args"}]` 或 `NULL`；`ToolMessage → role="tool"` + `tool_call_id`。其他类型抛 `TypeError`。
  - `MessageRepository.load_history(conversation_id: int) -> list[BaseMessage]`：按 id 升序还原，`AIMessage(content=content or "", tool_calls=[{"id","name","args","type":"tool_call"}])`。
  - `FaqItem`（dataclass：`question`、`answer`、`category`）；`FaqRepository.search(keyword: str, limit: int) -> list[FaqItem]`：`question LIKE %kw% OR answer LIKE %kw%`，按 id 升序，`LIMIT limit`（调用方传 max+1）。
  - `TicketRecord`（dataclass：`ticket_no`、`ticket_type: TicketType`、`status: TicketStatus`）；`TicketLimitError(Exception)`。
  - `TicketRepository.find_pending(conversation_id, ticket_type: TicketType) -> TicketRecord | None`。
  - `TicketRepository.create(conversation_id, description, ticket_type, *, today: date | None = None) -> TicketRecord`：一个事务内取当日最大号 +1、插入工单、把会话状态改成「已转人工」。`IntegrityError` 时回滚重试一次；序号会超过 999 时抛 `TicketLimitError`。取号逻辑放在可替换的方法 `_next_ticket_no(session, day: date) -> str`，供撞号测试 monkeypatch。

- [ ] **Step 1: 写失败测试**
  - conversations：`test_create_and_get_owned`（他人 user_id 返回 `None`；不存在的 id 返回 `None`）。
  - messages：`test_append_and_load_round_trip`：写入 Human、带 tool_calls 的 AI（content ""）、ToolMessage(`tool_call_id="c1"`)、最终 AI，读回类型、content、`tool_calls[0]["args"]`、`tool_call_id` 一致，且 AI 空 content 在库里为 NULL。
  - messages（Review Focus 5）：`test_trimmed_history_starts_with_human`：写入 3 轮带工具的对话，`trim_history(load_history(...), budget=60)` 的结果非空时第一条是 `HumanMessage`，且不存在没有对应 AI tool_call 的 ToolMessage。
  - faq（用 `seeded_session_factory`）：`test_search_hits_return_policy`（keyword `"return"` 至少 1 条）；`test_search_misses_postage`（`"postage"` 0 条）；`test_search_case_insensitive`（`"RETURN"` 与 `"return"` 结果相同）；`test_search_respects_limit`（`limit=2` 时 `"the"` 返回 2 条）。
  - tickets：`test_ticket_no_sequence`（`today=date(2026,11,11)` 连建两张：`T20261111001`、`T20261111002`；会话状态变 `escalated`）；`test_ticket_no_resets_per_day`；`test_find_pending`；`test_ticket_limit`（预插 `T20261111999` 后建单抛 `TicketLimitError`）。
  - tickets（Review Focus 3）：`test_retry_once_on_collision`：预插 `T20261111001`，monkeypatch `_next_ticket_no` 首次返回 `"T20261111001"`、之后走原逻辑，`create` 成功返回 `T20261111002`。
- [ ] **Step 2: 运行** `uv run pytest tests/repositories -v`，预期 FAIL。
- [ ] **Step 3: 实现** 四个仓储。
- [ ] **Step 4: 运行** `uv run pytest tests/repositories -v` 预期 PASS；`uv run pytest` 全绿。
- [ ] **Step 5: 提交** `feat: add repositories with enum mapping and ticket numbering`

---

### Task 4: Tool Registry

**Files:**
- Create: `app/tools/__init__.py`、`app/tools/registry.py`
- Test: `tests/tools/__init__.py`、`tests/tools/test_registry.py`

**Interfaces:**
- Produces:
  - `ToolContext`（frozen dataclass）：`conversation_id: int`、`session_factory: async_sessionmaker[AsyncSession]`、`max_results: int`。
  - `ToolResult`（dataclass）：`call_id: str`、`name: str`、`ok: bool`、`content: str`；方法 `to_message() -> ToolMessage`（`content`、`tool_call_id=call_id`、`name`）。
  - `ToolRegistry(timeout_seconds: float, max_retries: int, backoff_seconds: float = 0.2)`：
    - `register(tool: BaseTool) -> None`（重名抛 `ValueError`）；`names -> list[str]`；`bind_schemas() -> list[BaseTool]`（原样交给 `bind_tools`）。
    - `async execute(call: ToolCall, context: ToolContext) -> ToolResult`。
  - 工具约定（Task 5、6 遵守）：每个工具的 `args_schema` 带字段 `context: Annotated[Any, InjectedToolArg]`；工具是 `async` 函数，返回 `dict`，必含 `"ok": bool`。registry 用 `json.dumps(payload)` 生成 `content`，`ok` 取自 payload。
- 执行策略（错误 content 的 JSON 文案固定如下）：

| 情况 | content | 重试 |
|---|---|---|
| 未知工具 | `{"ok": false, "error": "Unknown tool"}` | 否 |
| `pydantic.ValidationError` | `{"ok": false, "error": "Invalid arguments: <各 err['msg'] 用 '; ' 连接>"}` | 否 |
| `TimeoutError`（`asyncio.wait_for`）或 `sqlalchemy.exc.OperationalError` / `InterfaceError` | 重试耗尽后 `{"ok": false, "error": "The lookup timed out. Please try again later."}` 或 `{"ok": false, "error": "The lookup service is temporarily unavailable."}` | 是，最多 `max_retries` 次，等待 `backoff_seconds * 2**attempt` |
| 其他异常 | `{"ok": false, "error": "The lookup failed due to an internal error."}`；`logger.error` 只记工具名和异常类名 | 否 |

- [ ] **Step 1: 写失败测试**（测试里定义假工具：`echo`（返回 `{"ok": True, "echo": x}`）、`slow`（`await asyncio.sleep(1)`）、`flaky`（前 N 次抛 `OperationalError("x", {}, Exception())`）、`boom`（抛 `RuntimeError("secret 13800001001")`），registry 用 `timeout_seconds=0.05, backoff_seconds=0`）
  - `test_execute_success`：`ok is True`，`json.loads(content)["echo"]` 正确，`to_message().tool_call_id == call["id"]`。
  - `test_injected_context_hidden_and_passed`：`bind_schemas()[0].tool_call_schema` 的 JSON schema 里没有 `context`；工具内部拿到的 context 就是传入对象。
  - `test_unknown_tool`、`test_validation_error_not_retried`（调用次数 1，content 以 `Invalid arguments:` 开头）。
  - `test_timeout_retried_then_fails`（`max_retries=2` → 调用 3 次，超时文案）。
  - `test_transient_db_error_recovers`（`flaky` 失败 1 次后成功，`ok is True`）。
  - `test_unexpected_error_is_generic_and_not_logged_verbatim`：content 为通用文案；`caplog` 文本含 `RuntimeError`，不含 `13800001001`。
  - `test_duplicate_register_raises`。
- [ ] **Step 2: 运行** `uv run pytest tests/tools/test_registry.py -v`，预期 FAIL。
- [ ] **Step 3: 实现** `app/tools/registry.py`。参数校验交给 `tool.ainvoke({**call["args"], "context": context})` 自身抛出的 `ValidationError`。
- [ ] **Step 4: 运行** 预期 PASS；`uv run pytest` 全绿。
- [ ] **Step 5: 提交** `feat: add tool registry with validation, timeout and retry`

---

### Task 5: Mock 数据与订单 / 物流 / 商品工具

**Files:**
- Create: `app/tools/mock_data.py`、`app/tools/definitions/__init__.py`、`order.py`、`logistics.py`、`product.py`
- Test: `tests/tools/test_mock_data.py`、`test_order_tools.py`、`test_product_tool.py`

**Interfaces:**
- Consumes: `ToolContext`、工具约定（Task 4）。
- Produces:
  - `mock_data.normalize_phone(raw: str) -> str`：去空格、`-`、`(`、`)`；`+86` / `86` 开头且剩余 11 位时去掉国家码。
  - `mock_data.mask_phone(phone: str) -> str`：前 3 + `****` + 后 4。
  - `mock_data.get_order(order_id: str) -> MockOrder | None`；`find_order_by_phone(phone: str) -> MockOrder | None`；`get_logistics(order_id: str) -> MockLogistics | None`。订单 1001–1020，`phone = "1380000" + order_id`；字段以 `random.Random(int(order_id))` 生成且固定：`status ∈ {paid, shipped, in_transit, delivered, cancelled}`、1–3 个商品（取自商品目录）、`total_amount`（保留 2 位）、`created_at`（2026-10-01 起 0–30 天内）。**1001 固定为 `in_transit`**（验收 1 用）。物流：`carrier`、`tracking_no`、`status`、`events: list[{time, location, description}]`（新的在前）；`paid` / `cancelled` 订单无物流。
  - `mock_data.CATEGORIES = ("electronics", "apparel", "home", "beauty", "sports", "books")`；`PRODUCTS: list[MockProduct]`：静态目录，electronics 14 个，其余分类 4–6 个，名称和描述写死（英文），`price` 与 `stock` 以商品 id 为种子生成。`search_products(keyword: str | None, category: str | None) -> list[MockProduct]`。
  - 工具（`@tool`，名字即函数名）：
    - `query_order(order_id: str | None, phone: str | None)`：`order_id` 匹配 `^\d{4,12}$`；`phone` 先 `normalize_phone` 再匹配 `^\+?\d{7,15}$`；model_validator 要求至少一个，错误文案 `Provide an order_id or a phone number.`。找到 → `{"ok": True, "found": True, "order": {order_id, phone(脱敏), status, items, total_amount, created_at}}`；否则 / 两者不属于同一订单 → `{"ok": True, "found": False, "message": "No matching order found."}`。
    - `query_logistics(order_id: str)`：→ `{"ok": True, "found": True, "logistics": {...}}`；无物流 → `{"ok": True, "found": True, "logistics": None, "message": "This order has not shipped yet."}`；订单不存在 → `found: False` + `No matching order found.`。
    - `query_product(keyword: str | None, category: Literal[CATEGORIES] | None)`：至少一个，错误文案 `Provide a keyword or a category.`。取 `max_results + 1` 判断截断，返回 `{"ok": True, "items": [...<=max_results], "truncated": bool}`；截断时加 `"hint": "More than 10 results. Ask the user to narrow down (e.g. add a category or a more specific keyword)."`（数字取 `context.max_results`）。
  - 英文 docstring：说明用途、两种查询键、何时调用。

- [ ] **Step 1: 写失败测试**（直接 `await tool.ainvoke({..., "context": ctx})`，ctx 用 `max_results=10`，session_factory 可传 `None`）
  - `test_orders_deterministic`：`get_order("1005")` 两次相等；`get_order("999")`、`get_order("1021")` 为 `None`。
  - `test_order_and_phone_point_to_same_order`：按 `"1007"` 与按 `"13800001007"` 查到的 order 相等；两者都给且匹配 → found；`order_id="1007", phone="13800001008"` → `found is False`。
  - `test_phone_masked`：`order["phone"] == "138****1007"`，且原手机号不出现在 JSON 中。
  - Review Focus 4：`test_phone_formats_normalized`：`"+86 138-0000-1007"`、`"(138) 0000 1007"`、`"8613800001007"` 都 found 且 order_id 为 1007。
  - `test_query_order_requires_one_key`：两者都空 → `ValidationError`。
  - `test_order_1001_in_transit_with_events`：`query_logistics("1001")` 的 `logistics["events"]` 非空；与 `query_order("1001")` 的 status 一致。
  - `test_logistics_not_shipped`：找一个 status 为 `paid` 的订单，返回 `logistics is None` 与固定文案。
  - `test_product_electronics_truncated`：category=`electronics` → 10 条、`truncated is True`、有 hint；`test_product_small_result`：category=`books` → `truncated is False`、无 hint；`test_product_keyword_case_insensitive`；`test_product_requires_one`；`test_product_bad_category` → `ValidationError`。
- [ ] **Step 2: 运行** `uv run pytest tests/tools -v`，预期新测试 FAIL。
- [ ] **Step 3: 实现** mock_data 与三个工具。
- [ ] **Step 4: 运行** 预期 PASS；`uv run pytest` 全绿。
- [ ] **Step 5: 提交** `feat: add order, logistics and product mock tools`

---

### Task 6: FAQ 与工单工具 + 默认 registry

**Files:**
- Create: `app/tools/definitions/faq.py`、`ticket.py`
- Modify: `app/tools/__init__.py`
- Test: `tests/tools/test_faq_tool.py`、`test_ticket_tool.py`、`test_build_registry.py`

**Interfaces:**
- Consumes: `FaqRepository`、`TicketRepository`、`TicketLimitError`（Task 3）；工具约定（Task 4）。
- Produces:
  - `query_faq(keyword: str)`：strip 后匹配 `^[A-Za-z][A-Za-z'-]*( [A-Za-z][A-Za-z'-]*){0,2}$`（1–3 个英文单词）。用 `FaqRepository(context.session_factory).search(keyword, context.max_results + 1)`。命中 → `{"ok": True, "items": [{question, answer, category}], "truncated": bool}`（截断时加与 Task 5 同款 hint）；无结果 → `{"ok": True, "items": [], "truncated": False, "message": "No FAQ matched."}`。docstring 写明：把用户问题提炼成 1–3 个英文关键词。
  - `create_ticket(description: str (strip, 1–1000), ticket_type: Literal["after_sales", "complaint", "inquiry"])`：先 `find_pending`，存在 → `{"ok": True, "ticket_no", "ticket_type", "status": "pending", "existing": True}`；否则 `create` → 同结构 `existing: False`；`TicketLimitError` → `{"ok": False, "error": "Daily ticket limit reached. Please try again tomorrow."}`。docstring 写明：只有用户明确要求转人工或建工单时才调用。
  - `app/tools/__init__.py`：`build_registry(settings: Settings) -> ToolRegistry`，按设置构造并注册五个工具；`TOOL_NAMES = ("query_order", "query_logistics", "query_product", "query_faq", "create_ticket")`。

- [ ] **Step 1: 写失败测试**（`seeded_session_factory` + 先用 `ConversationRepository.create` 建会话）
  - faq：`test_faq_return_policy_hits`；`test_faq_postage_misses`（`items == []` 且固定文案）；`test_faq_rejects_non_english_or_long`（`"邮费"`、`"a b c d"` → `ValidationError`）；`test_faq_truncation`（`max_results=1` 时 keyword `"order"` → 1 条、`truncated is True`）。
  - ticket：`test_create_ticket_escalates`（`existing is False`，ticket_no 以 `T` 开头共 12 位，会话状态 `escalated`）；`test_create_ticket_dedupes`（同类型再建 → 同 ticket_no、`existing is True`）；`test_different_type_creates_new`；`test_ticket_limit_returns_error`（monkeypatch `TicketRepository.create` 抛 `TicketLimitError`）。
  - registry：`test_build_registry_names`（`names == list(TOOL_NAMES)`）；`test_bound_schemas_hide_context`（五个工具的 `tool_call_schema` 里都没有 `context`）。
- [ ] **Step 2: 运行** `uv run pytest tests/tools -v`，预期新测试 FAIL。
- [ ] **Step 3: 实现**。
- [ ] **Step 4: 运行** 预期 PASS；`uv run pytest` 全绿。
- [ ] **Step 5: 提交** `feat: add faq and ticket tools and default registry`

---

### Task 7: 单轮编排 ChatService

**Files:**
- Modify: `app/services/chat_service.py`（重写）
- Modify: `tests/fakes.py`（新增 `ToolScriptedChatModel`，保留 `ScriptedChatModel`）
- Modify: `tests/services/test_chat_service.py`（重写）

**Interfaces:**
- Consumes: `ToolRegistry`、`ToolContext`、`ToolResult`（Task 4）；`MessageRepository`（Task 3）；`trim_history`（Ch01）。
- Produces（`app/services/chat_service.py`）：
  - `TextDelta(text: str)`、`ToolStatus(call_id: str, name: str, status: Literal["running", "done"], ok: bool | None)`（frozen dataclass）；`ChatEvent = TextDelta | ToolStatus`。
  - `EmptyReplyError`（保留）。
  - `ChatService(model: BaseChatModel, registry: ToolRegistry, prompt: ChatPromptTemplate, messages: MessageRepository, session_factory: async_sessionmaker[AsyncSession], *, history_token_budget: int, max_results: int, max_calls_per_turn: int, token_counter: TokenCounter = count_tokens_approximately)`。
  - `async stream_turn(conversation_id: int, message: str) -> AsyncIterator[ChatEvent]`。
- 测试替身 `tests/fakes.py::ToolScriptedChatModel(BaseChatModel)`：字段 `responses: list[list[AIMessageChunk]]`（每次流式调用弹出下一组）、`fail_on_call: int | None`（第几次调用（从 0 起）在吐完第一个 chunk 后抛 `RuntimeError`）、`seen_inputs: list[list[BaseMessage]]`、`seen_tools: list[list[str] | None]`（每次调用收到的工具名，未绑定为 `None`）。`bind_tools(tools, **kw)` 返回 `self.bind(tools=[convert_to_openai_tool(t) for t in tools])`，`_astream` 从 `kwargs.get("tools")` 记录名字。辅助函数 `tool_call_chunks(call_id, name, args_json, index=0) -> list[AIMessageChunk]`：首块带 id 和 name，参数 JSON 拆成两块。

- 编排算法（实现必须满足）：

```
history = trim_history(await messages.load_history(cid), budget, counter)
base = prompt.format_messages(history=history, input=message)
first = None
async for chunk in model.bind_tools(registry.bind_schemas()).astream(base):
    if chunk.text: yield TextDelta(chunk.text)
    first = chunk if first is None else first + chunk
calls = first.tool_calls + [invalid → {"id", "name", "args": {}, "invalid": True}]
if not calls:
    require non-empty text → else EmptyReplyError
    await messages.append_turn(cid, [Human(message), AI(text)]); return
ai_call_msg = AIMessage(content=preamble, tool_calls=[{id,name,args}...])
for i, call in enumerate(calls):
    yield ToolStatus(id, name, "running", None)
    result = invalid      → ToolResult(ok=False, content='{"ok": false, "error": "Invalid tool arguments (not valid JSON)."}')
             i >= max     → ToolResult(ok=False, content='{"ok": false, "error": "Too many tool calls in one turn"}')
             otherwise    → await registry.execute(call, ToolContext(cid, session_factory, max_results))
    yield ToolStatus(id, name, "done", result.ok)
final_parts = stream model.astream(base + [ai_call_msg, *tool_messages])   # 不绑工具
require non-empty → else EmptyReplyError
await messages.append_turn(cid, [Human, ai_call_msg, *tool_messages, AI(final)])
```

- [ ] **Step 1: 写失败测试**（`session_factory` + 真 `ToolRegistry`，注册测试里的假工具 `lookup`（返回 `{"ok": True, "v": 1}`）与 `fails`（返回 `{"ok": False, "error": "x"}`），会话先用 `ConversationRepository.create` 建好）
  - `test_no_tool_streams_and_persists`：事件全是 `TextDelta`；库里 2 条消息；`seen_tools[0] == ["lookup", "fails"]`。
  - `test_single_tool_round`：事件顺序 `[ToolStatus running, ToolStatus done(ok=True), TextDelta...]`；第二次调用 `seen_tools[1] is None`；第二次调用输入最后两条是带 tool_calls 的 AIMessage 和 ToolMessage；库里 4 条，role 依次 `user, assistant, tool, assistant`。
  - `test_preamble_text_kept`：首调先吐文字再吐工具调用 → 文字作为 TextDelta 推出，并存进 assistant(tool_calls) 消息的 content。
  - `test_two_tools_in_one_response`：一个响应里两个 tool call（index 0/1）→ 两组 running/done，库里 5 条。
  - `test_calls_over_limit_get_error`：`max_calls_per_turn=1`，两个调用 → 第二个 `ok is False`，其 ToolMessage content 含 `Too many tool calls in one turn`，且假工具只被执行 1 次。
  - `test_tool_failure_still_converges`：`fails` → done `ok=False`，最终回答照常流出并落库。
  - Review Focus 1：`test_invalid_tool_args_fed_back`：tool call chunk 的参数为 `'{"x": '`（非法 JSON）→ done `ok=False`，ToolMessage content 含 `Invalid tool arguments`，最终回答照常。
  - `test_second_call_failure_persists_nothing`：`fail_on_call=1` → 迭代抛 `RuntimeError`，库里 0 条。
  - `test_empty_final_reply_raises`：第二次调用只返回空串 → `EmptyReplyError`，库里 0 条。
  - Review Focus 2：`test_closed_early_persists_nothing`：拿到第一个事件后 `await gen.aclose()` → 库里 0 条。
  - `test_history_loaded_from_db`：第一轮后第二轮的 `seen_inputs` 包含上一轮的 Human / AI / Tool 消息。
- [ ] **Step 2: 运行** `uv run pytest tests/services/test_chat_service.py -v`，预期 FAIL。
- [ ] **Step 3: 实现** `ToolScriptedChatModel` 与新 `ChatService`。
- [ ] **Step 4: 运行** 预期 PASS。此时 `tests/api`、`evals` 仍引用旧接口，失败留给 Task 8；运行 `uv run pytest tests --deselect tests/api` 确认其余全绿。
- [ ] **Step 5: 提交** `feat: rewrite chat service as single-round tool orchestration`

---

### Task 8: 接口、依赖与 SSE 帧

**Files:**
- Modify: `app/schemas/chat.py`、`app/core/sse.py`、`app/api/deps.py`、`app/api/routes/chat.py`、`app/main.py`
- Delete: `app/memory/store.py`、`tests/memory/test_store.py`
- Modify: `tests/api/conftest.py`、`tests/api/test_chat.py`、`tests/core/test_sse.py`

**Interfaces:**
- Consumes: `ChatService`、`TextDelta`、`ToolStatus`（Task 7）；`build_registry`（Task 6）；`ConversationRepository`（Task 3）；engine 工具函数（Task 2）。
- Produces:
  - `ChatRequest`：`conversation_id: int | None = None (ge=1)`、`user_id: str`（strip，1–64）、`message`（不变）。`session_id` 移除。
  - `app/core/sse.py`：`conversation_event(conversation_id: int)` → `event="conversation"`、`data={"conversation_id": id}`；`tool_event(status: ToolStatus)` → `event="tool"`、`data={"call_id","name","status","ok"}`；`done_event(conversation_id: int)` → `data={"conversation_id": id}`；`delta_event` / `error_event` 不变（`error` 键）。
  - `app/api/deps.py`（全部 `lru_cache`）：`get_engine() -> AsyncEngine`、`get_session_factory()`、`get_registry()`、`get_conversation_repository()`、`get_chat_service()`；删除 `get_session_store`。
  - `resolve_conversation(request: ChatRequest, repo: Annotated[ConversationRepository, Depends(get_conversation_repository)]) -> int`：`conversation_id` 为空 → `repo.create(user_id)`；`get_owned` 返回 `None` → `HTTPException(404, "Conversation not found.")`；`sqlalchemy.exc.OperationalError` / `InterfaceError` → `logger.exception` 后 `HTTPException(503, "Database unavailable. Please try again later.")`。
  - 路由：`chat_stream(request, conversation_id = Depends(resolve_conversation), service = Depends(get_chat_service))` 先 yield `conversation_event`，再把 `TextDelta → delta_event`、`ToolStatus → tool_event`，成功 yield `done_event(conversation_id)`；任何异常 → `logger.exception("Chat stream failed for conversation %s", id)` + `error_event(UPSTREAM_ERROR_MESSAGE)`（文案沿用 Ch01）。
  - `app/main.py`：加 `lifespan`，关闭时 `await get_engine().dispose()`（仅当 engine 已创建：用 `get_engine.cache_info().currsize`）。

- [ ] **Step 1: 改写测试**
  - `tests/api/conftest.py`：`make_env(responses=..., fail_on_call=None)` 构建 app，用 `session_factory` fixture 的 SQLite factory 覆盖 `get_session_factory`，并覆盖 `get_conversation_repository`、`get_chat_service`（`ToolScriptedChatModel` + `build_registry(test_settings)`）。`Env` 带 `client`、`model`、`session_factory`。
  - `test_sse.py`：三个新/改帧函数的 event 与 data。
  - `test_chat.py`：
    - `test_new_conversation_frames`：`conversation_id=None` → 首帧 `("conversation", {"conversation_id": 1})`，随后 delta，最后 `("done", {"conversation_id": 1})`。
    - `test_tool_frames_order`：首调吐 `query_order` 调用 `{"order_id": "1001"}` → 帧序 `conversation, tool(running), tool(done, ok=True), delta..., done`。
    - `test_continue_conversation`：第二次带 `conversation_id=1` 同 user → 200，模型第二轮输入含上一轮内容。
    - `test_unknown_conversation_404`、`test_other_users_conversation_404`（JSON `detail == "Conversation not found."`）。
    - `test_db_unavailable_503`：覆盖 `get_conversation_repository` 为 `create` 抛 `OperationalError` 的桩 → 503 和固定文案。
    - `test_upstream_failure_error_frame`：`fail_on_call=0` → 最后一帧 `("error", {"error": "Upstream model request failed. Please try again later."})`，无 done。
    - `test_validation_422`：`message` 全空格、超 4000、`user_id` 为空、`conversation_id=0` → 422。
- [ ] **Step 2: 运行** `uv run pytest tests/api tests/core -v`，预期 FAIL。
- [ ] **Step 3: 实现** 上述改动，删除 `InMemorySessionStore` 及其测试。
- [ ] **Step 4: 运行** `uv run pytest` 预期全绿（`evals/run_prompt_eval.py` 不在测试路径，Task 9 再改）。
- [ ] **Step 5: 提交** `feat: wire tool-enabled chat stream with conversation frames`

---

### Task 9: Prompt、评估集、Demo 与文档

**Files:**
- Modify: `app/prompts/customer_service.py`、`tests/prompts/test_customer_service.py`
- Create: `evals/harness.py`、`evals/tool_cases.jsonl`、`evals/run_tool_eval.py`
- Modify: `evals/run_prompt_eval.py`、`evals/prompt_cases.jsonl`（如有依赖「无工具」的期望则调整）
- Modify: `scripts/demo.ps1`、`scripts/payloads/*`、`Makefile`、`README.md`

**Interfaces:**
- Consumes: 全部前序任务。
- Produces:
  - `evals/harness.py`：`async build_eval_service(settings) -> tuple[ChatService, ConversationRepository]`：内存 SQLite + `create_all` + `load_sql_file(02_seed.sql)` + 真实上游模型 + `build_registry(settings)`。评估不依赖 Docker。
  - `evals/run_tool_eval.py`：每条用例只跑**首调**（`model.bind_tools(registry.bind_schemas())`，输入为 `prompt.format_messages(history=[], input=case.input)`），比较首个 tool call 的名字与 `expect_args` 子集（字符串比较不区分大小写）。`expect_tool: null` 表示不应调用工具。输出每条结果与准确率；准确率 < 0.9 退出码 1。`repeat` 字段 > 1 的用例重复运行，只报告命中率、不计入准确率门槛。

- [ ] **Step 1: 写失败测试** `tests/prompts/test_customer_service.py`：渲染后的系统提示不含 `no tools`；含 `truncated`、`order ID or phone`（不区分大小写）、`explicitly asks`；保留原有 6 条规则相关断言中仍成立的部分。
- [ ] **Step 2: 运行** `uv run pytest tests/prompts -v`，预期 FAIL。
- [ ] **Step 3: 改 `_SYSTEM_TEMPLATE`**：规则 2 改为——必须用工具查订单、物流、商品、店铺政策，不得编造；查订单 / 物流缺订单号和手机号时先问（"order ID or phone number"）；工具结果 `found: false` 或 FAQ 无匹配时如实说明并主动提出可以建工单。新增规则：仅当用户明确要求转人工或建工单时才调用 `create_ticket`（"only when the customer explicitly asks"），建好后告诉用户工单号；结果带 `truncated` 时先展示已有结果，再请用户缩小范围。其余规则保持。
- [ ] **Step 4: 运行** `uv run pytest` 全绿。
- [ ] **Step 5: 评估集** `evals/tool_cases.jsonl`（字段 `id, input, expect_tool, expect_args, repeat?`），15 条英文：
  - `Where is my order 1001?` → `query_logistics {"order_id": "1001"}`（验收 1）
  - `Can you check order 1003 for me?` → `query_order {"order_id": "1003"}`
  - `I don't remember my order number, my phone is 13800001005` → `query_order {"phone": "13800001005"}`
  - `What headphones do you sell?` → `query_product {"keyword": "headphones"}`
  - `Show me your electronics` → `query_product {"category": "electronics"}`
  - `What is your return policy?` → `query_faq`（验收 2）
  - `How long do refunds take?` → `query_faq`
  - `Which payment methods do you accept?` → `query_faq`
  - `How much is postage?` → `query_faq`，`repeat: 5`（验收 3：漏召回率统计，见 Step 7）
  - `Hi there!` → `null`
  - `Thanks, that's all.` → `null`
  - `This is the worst service ever, my parcel is late again.` → 不得为 `create_ticket`（`expect_tool: "not:create_ticket"`）
  - `Please create a ticket, I want a human to handle my broken blender.` → `create_ticket {"ticket_type": "after_sales"}`
  - `I want to file a complaint about the courier being rude.` → `create_ticket {"ticket_type": "complaint"}`
  - `Is order 1002 shipped yet?` → `query_logistics {"order_id": "1002"}`
- [ ] **Step 6: 实现** `evals/harness.py`、`evals/run_tool_eval.py`；`run_prompt_eval.py` 改用 `build_eval_service`（每条用例新建会话，走完整 `stream_turn`，只拼接 `TextDelta`）。Makefile 加 `eval-tool: uv run python -m evals.run_tool_eval`，并让 `eval` 依赖它。
- [ ] **Step 7: 运行真实上游**（会产生少量 API 费用，属计划内）：`uv run python -m evals.run_tool_eval` 准确率 ≥ 0.9；另外对「postage」用例跑完整 `stream_turn` 5 次，记录 `query_faq` 的关键词与是否命中（预期 0 命中），把漏召回率和模型实际提取的关键词写进 dev-notes。`uv run python -m evals.run_prompt_eval` 与 `run_extract_eval` 仍通过。未达标时按 systematic-debugging 调 prompt，并记录每次修改。
- [ ] **Step 8: Demo**：payload 改为新格式（`user_id: "demo-user"`），三条验收语句：`Where is my order 1001?`、`What is your return policy?`、`How much is postage?`，均 `conversation_id: null`。`demo.ps1` 依次 curl 并打印原始 SSE。README 更新：端点表（新请求体与五种帧）、`make db-up` 启动步骤、新配置表行、Makefile 目标、工具列表与 mock 演示输入（1001–1020 ↔ 手机号、`electronics` 超 10 条）。
- [ ] **Step 9: 提交** `feat: tool-aware prompt, tool eval set and ch02 demo`

---

### Task 10: MySQL 集成测试与验收

**Files:**
- Create: `tests/integration/__init__.py`、`tests/integration/conftest.py`、`tests/integration/test_mysql.py`

**Interfaces:**
- Consumes: Task 2 engine、Task 3 仓储、Task 6 工具。
- Produces: fixture `mysql_session_factory`：读取环境变量 `DATABASE_URL`，没有则用 Global Constraints 里的默认值（不读 `.env`，不构造 `Settings`，避免依赖 API key）建 engine，`asyncio.wait_for(conn.execute(text("SELECT 1")), 3)` 失败则 `pytest.skip("MySQL not reachable; run make db-up")`。测试只操作自己新建的会话，结束时删除本测试写入的 tickets / messages / conversations。

- [ ] **Step 1: 写测试**（全部标 `@pytest.mark.mysql`）
  - `test_schema_and_seed`：四张表存在；faq 12 行。
  - `test_chinese_enum_round_trip`：建会话 → 建工单（`after_sales`）→ 原生 SQL 读出 `ticket_type == "售后"`、会话 `status == "已转人工"`；仓储读回英文枚举。
  - `test_ticket_no_on_mysql`：同一天连建两张不同类型工单，序号连续。
  - `test_message_round_trip_mysql`：`append_turn` + `load_history` 含 tool_calls JSON。
- [ ] **Step 2: 运行** `make db-up` 后 `make test-mysql`，预期 PASS；`uv run pytest`（无 Docker 时）显示这些用例 skipped 而非失败。Docker 未启动则停下来请用户启动 Docker Desktop。
- [ ] **Step 3: 端到端验收**：`make dev` 后 `make demo`：
  1. 订单 1001：出现 `event: tool` running/done（`query_logistics` 或 `query_order`），回答含物流信息；
  2. 退货政策：`query_faq` done `ok=true`，回答引用 FAQ 内容；
  3. 邮费：`query_faq` 无匹配，回答说明没找到并主动提出建工单。
  把三段 SSE 原文存到 `dev-notes/ch02-demo-output.txt`；并用 `docker compose exec mysql mysql -ucs -pcs customer_service -e "SELECT role, LEFT(content,40), tool_call_id FROM messages"` 确认落库。
- [ ] **Step 4: 提交** `test: mysql integration tests and ch02 acceptance output`

---

## 计划外（后端完成后）

聊天页改造按 Vibe Coding 进行（spec 第 10 节）：保存 `conversation_id` / `user_id`、处理 `conversation` / `tool` 帧、气泡显示工具标记。不走 brainstorm / TDD / code review。
