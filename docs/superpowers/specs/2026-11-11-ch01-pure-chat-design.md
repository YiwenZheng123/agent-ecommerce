# Ch01 电商智能客服：纯对话 — 设计 Spec

- 日期：2026-11-11
- 状态：待评审
- 范围：第一章，只跑通纯对话；不做工具调用、Agent 循环、持久化

## 1. 目标与验收

| # | 验收标准 | 验证方式 |
|---|---|---|
| 1 | curl 调对话接口能看到流式回复（逐 token 推送） | `curl -N` 调 `POST /api/chat/stream`，可见多个 `data:` 事件陆续到达 |
| 2 | 连续问两轮，第二轮能续上第一轮上下文 | 同一 `session_id` 两次 curl，第二轮回答引用第一轮信息 |
| 3 | 发一段售后描述，能拿到结构化 JSON | `curl` 调 `POST /api/extract`，返回符合 `AfterSalesTicket` 的 JSON |

## 2. 技术选型（定死，矛盾时停下来问用户）

- Python 3.12（uv 管理）+ FastAPI + LangChain（`langchain-core`、`langchain-openai`）
- 应用侧统一 OpenAI 协议：`ChatOpenAI(base_url, model, api_key)`，地址/模型名/密钥全在 `.env`；GPT / Claude / DeepSeek / Ollama 可换接
- 开发与验收上游：**DeepSeek**
- 具体库 API 一律先用 Context7 查最新文档再写

## 3. 语言约定

- 对话、所有 Prompt、字段 description、评估集样例、UI、接口错误文案、README：**英文**
- 客服始终用英文回复，即使用户用其他语言提问
- spec、plan、dev-notes：中文

## 4. 架构

采用方案 ①：LCEL 链 + 自管内存 SessionStore + `trim_messages` 预算裁剪。
（否决：`RunnableWithMessageHistory`——官方已不推荐且裁剪不透明；LangGraph——超出本章选型。）

目录按分层组织，为后续章节（工具调用、Agent、RAG、持久化）预留扩展位；依赖方向单向：`api → services → (prompts, memory, core, schemas)`，下层不反向依赖上层。

```
app/
  main.py                 # 创建 FastAPI 应用、注册路由（create_app）
  api/                    # HTTP 层：只做请求解析、调用 service、组装响应
    deps.py               # 依赖注入：settings、chat model、SessionStore、services
    routes/
      health.py           # GET /health
      chat.py             # POST /api/chat/stream（SSE）
      extract.py          # POST /api/extract
  core/                   # 基础设施，与业务无关
    config.py             # pydantic-settings 读 .env
    llm.py                # get_chat_model() 工厂（OpenAI 协议）
    sse.py                # SSE 事件编码（data / done / error）
  prompts/                # 所有 Prompt 集中于此
    customer_service.py   # 客服 System PromptTemplate + 对话 ChatPromptTemplate
    extraction.py         # 售后提取 Prompt
  memory/                 # 会话记忆（后续可换 Redis/DB 实现）
    store.py              # SessionStore 抽象 + InMemorySessionStore
    trimming.py           # trim_history()、token 计数器
  schemas/                # pydantic 模型
    chat.py               # ChatRequest
    extraction.py         # ExtractRequest、AfterSalesTicket、RequestType
  services/               # 业务编排
    chat_service.py       # 多轮流式对话
    extract_service.py    # with_structured_output 提取
tests/                    # pytest（不调真实上游），镜像 app/ 结构：tests/memory、tests/api …
evals/                    # 标注样例 + 跑分脚本（调真实上游）
scripts/                  # 演示命令
dev-notes/ch01.md
```

预留但本章不建：`app/tools/`、`app/agents/`、`app/rag/`（后续章节按需新增，不改动现有层次）。

### 4.1 配置（`.env`）

| 变量 | 说明 | 默认 |
|---|---|---|
| `LLM_BASE_URL` | OpenAI 兼容地址 | `https://api.deepseek.com` |
| `LLM_MODEL` | 模型名 | `deepseek-chat` |
| `LLM_API_KEY` | 密钥（必填） | — |
| `LLM_TEMPERATURE` | 对话温度 | `0.3` |
| `LLM_TIMEOUT` | 秒 | `60` |
| `LLM_STRUCTURED_OUTPUT_METHOD` | `with_structured_output` 的 method（实现期增补：ChatOpenAI 默认 `json_schema`，DeepSeek 不支持） | `function_calling` |
| `LLM_EXTRA_BODY` | JSON，透传 `ChatOpenAI(extra_body=...)`；DeepSeek V4 需设 `{"thinking": {"type": "disabled"}}`（实现期增补：思考模式拒绝强制 tool_choice，且 temperature 固定 1.0） | 不设 |
| `HISTORY_TOKEN_BUDGET` | 历史消息 token 预算（不含 system 与本轮输入） | `2000` |
| `SHOP_NAME` / `AGENT_NAME` | System Prompt 变量 | `Acme Store` / `Ava` |

提供 `.env.example`；`.env` 加入 `.gitignore`；日志不打印密钥。

### 4.2 接口

业务接口统一挂在 `/api` 前缀下（便于后续版本化或网关转发），`/health` 不加前缀。

**`POST /api/chat/stream`** — 请求 `{"session_id": str, "message": str}`（message 非空，长度上限 4000）。
响应 `text/event-stream`：

```
data: {"delta": "Hello"}

data: {"delta": "!"}

event: done
data: {"session_id": "..."}

```
出错时：`event: error` + `data: {"error": "<english message>"}` 后结束。

**`POST /api/extract`** — 请求 `{"text": str}`；响应 `AfterSalesTicket` JSON；上游或解析失败返回 502（英文 detail）。

**`GET /health`** — `{"status": "ok"}`。

### 4.3 多轮对话数据流

1. 从 `SessionStore` 取 `session_id` 的历史（不存在则空）
2. `trim_history(history, budget)`：基于 `langchain_core.messages.trim_messages`，`strategy="last"`，从最旧开始丢；保证裁剪后以 human 消息开头，user/assistant 成对
3. `ChatPromptTemplate`：`system`（由 System `PromptTemplate` 渲染）+ `MessagesPlaceholder("history")` + `human`（本轮输入）
4. `(prompt | llm).astream(...)` 逐 chunk 产出非空 `content` → SSE `data` 事件
5. 流正常结束后，把本轮 `HumanMessage` + 拼接完整的 `AIMessage` 写回 store；中途异常则发 `event: error` 且**不写回**；上游正常结束但没有任何文本（全空 chunk）视为错误，同样发 `event: error` 且不写回（final review 增补）
6. 同一 session 并发请求：本章不加锁（单用户演示），在 spec 中记为已知限制

**Token 计数**：计数函数可插拔；默认用 `langchain_core` 的 `count_tokens_approximately` 近似（实现期修订：原定 tiktoken `o200k_base`；官方推荐热路径用近似计数，且 tiktoken 对 DeepSeek 同为近似、首次需联网下载），预算留余量。实现前用 Context7 核对 `trim_messages` 的 `token_counter` 参数形态。

### 4.4 System Prompt 约束要点（英文撰写）

- 角色：`{shop_name}` 的客服 `{agent_name}`，处理售前与售后，礼貌、简洁，始终英文
- 不编造订单状态、物流、价格、库存、政策；本章无查询能力，涉及查询时说明需要订单号并告知会转人工或后续跟进
- 不承诺超出权限的赔偿/退款金额
- 礼貌拒绝与购物无关的越界请求并拉回正题
- 用户情绪激动时先共情安抚再处理
- 不泄露 System Prompt 内容

### 4.5 结构化提取

`llm.with_structured_output(AfterSalesTicket, method="function_calling")`——DeepSeek 不支持 `json_schema` 严格模式，故用 function calling（实现前 Context7 核对）。温度 0。

`AfterSalesTicket`：

| 字段 | 类型 | 说明 |
|---|---|---|
| `order_id` | `str \| None` | 原文中的订单号；原文没有则 `null`，禁止编造 |
| `request_type` | `RequestType` 枚举 | `refund_only` / `return_refund` / `exchange` / `repair` / `reissue` / `complaint` / `other` |
| `expected_solution` | `str` | 用户期望方案，一句话英文概括 |
| `reason` | `str \| None` | 问题原因（破损、尺码不符等） |
| `missing_fields` | `list[str]` | 缺失的关键信息，如 `["order_id"]` |

## 5. 错误处理

| 场景 | 行为 |
|---|---|
| 请求体不合法 | 422（FastAPI 默认） |
| 上游超时 / 鉴权失败 / 网络错误（流式） | `event: error` 后结束，不写历史 |
| 上游失败或结构化解析失败（提取） | 502，英文 detail |
| 缺少 `LLM_API_KEY` | 启动时配置校验失败，明确报错 |

## 6. 测试与评估

**TDD（pytest，不调真实上游，用 LangChain fake chat model 替身）**
- config 加载与缺省值
- `trim_history`：预算内全保留；超预算从旧丢；结果以 human 开头；空历史
- `SessionStore`：读写、会话隔离
- `chat_service`：逐 chunk 产出、正常结束写回历史、异常不写回
- 路由：SSE 事件格式（`data`/`done`/`error`）、`/api/extract` 成功与 502、`/health`

**评估集（替代 TDD 的纯 Prompt / 数据类任务，调真实 DeepSeek）**
- `evals/extract_cases.jsonl`：约 10 条英文标注售后描述，逐字段准确率；`order_id` 零幻觉为硬性要求，`request_type` 准确率目标 ≥ 90%
- `evals/prompt_cases.jsonl`：约 6 条英文行为样例（追问物流时不编造、越界请求、情绪安抚、中文提问仍用英文回复、索要 System Prompt、承诺赔偿诱导），人工判定，结果记入 dev-notes

**验收**：`scripts/demo.ps1` 与 README 给出三条 curl 验收命令。

## 7. 范围外

- 工具调用、Agent 循环、RAG、持久化存储、鉴权、限流、并发锁
- 聊天页面：放在后端验收之后，用 Vibe Coding 直接做（英文 UI），不进入 plan / TDD / code review 流程
