# E-Commerce Customer-Service Chat Backend (Chapter 2: Function Calling)

A FastAPI + LangChain + SQLAlchemy (async) backend for an English-language e-commerce support agent.
It talks to any OpenAI-compatible upstream (`ChatOpenAI(base_url, model, api_key)`), stores
conversations in MySQL, lets the model call tools (orders, logistics, products, FAQ, tickets) in a
single tool round per turn, streams replies and tool progress over SSE, and can extract a structured
after-sales ticket from free text.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Liveness check. |
| POST | `/api/chat/stream` | Body `{"conversation_id": null or int, "user_id": "...", "message": "..."}`. `conversation_id: null` starts a new conversation; an unknown or foreign conversation returns 404 before streaming. SSE frames: `event: conversation` `{"conversation_id"}` first, then any of `data: {"delta"}` (text) and `event: tool` `{"call_id", "name", "status": "running" or "done", "ok"}`, and finally `event: done` `{"conversation_id"}`. On upstream failure an `event: error` `{"error"}` is sent instead of `done` and the turn is not saved. |
| POST | `/api/extract` | Body `{"text": "..."}`. Returns an `AfterSalesTicket` JSON: `order_id`, `request_type`, `expected_solution`, `reason`, `missing_fields`. |

## Tools

| Tool | Purpose |
| --- | --- |
| `query_order` | Look up an order by order ID or phone number. |
| `query_logistics` | Shipping status and tracking events for an order. |
| `query_product` | Search products by keyword and/or category (max `TOOL_MAX_RESULTS` rows, then `truncated`). |
| `query_faq` | Keyword search over store policies (returns, refunds, payment, delivery charges). |
| `create_ticket` | Open a support ticket (`after_sales`, `complaint` or `inquiry`); only when the customer explicitly asks. |

Orders, logistics and products are deterministic mock data; FAQ entries and tickets live in MySQL.
Handy inputs for trying them out:

- Orders `1001`-`1020`; the phone number is `"1380000"` + the order ID (order 1001 is `13800001001`). Order 1001 is always in transit.
- Order lookups are scoped to the requesting `user_id`. Orders `1001`-`1010` are shared demo orders that every user owns; `1011`-`1020` belong to `customer-a` (odd IDs) and `customer-b` (even IDs). Asking for someone else's order, by order ID or phone, gets the same `found: false` reply as an unknown order, so order IDs cannot be probed. Try `"user_id": "customer-a"` with order 1011.
- `electronics` has 14 products, so `Show me your electronics` shows the more-than-10 truncation.
- FAQ: `What is your return policy?` hits; `How much is postage?` misses on purpose (the delivery-charges FAQ avoids the words "shipping" and "postage"), which motivates retrieval in the next chapter.

## Setup

```powershell
uv sync
Copy-Item .env.example .env
# then edit .env and set LLM_API_KEY (never commit .env)
make db-up    # start the Docker MySQL (schema and seed data are loaded from db/init)
# the container publishes host port 3307 (not 3306), so it does not clash with a local MySQL on 3306
```

## Chapter 3 setup (knowledge base)

Everything heavy stays on the F: drive: the uv cache (`F:/caches/uv`), the Hugging Face cache
(`HF_HOME=F:/caches/huggingface`) and the BGE-M3 model (`F:/models/bge-m3`).

1. Start Docker Desktop first.
2. `make db-up` starts MySQL and Milvus Standalone (with its etcd and MinIO) and waits until both are healthy.
   Milvus is published on host port 19531 (gRPC/HTTP) and 9092 (health), so it does not clash with other Milvus instances on 19530/9091.
3. Download the BGE-M3 model into `F:/models/bge-m3` with the command added in Task 4 (not available yet).
4. Check Milvus: `uv run python -c "from pymilvus import MilvusClient; print(MilvusClient(uri='http://127.0.0.1:19531').list_collections())"`

The new `.env` variables (`MILVUS_URI`, `KB_*`, `EMBEDDING_*`) are documented in `.env.example`.

## Run

```powershell
uv run uvicorn app.main:app --reload
```

Start the server from the repo root: `.env` is resolved relative to the working directory.

Or, with GNU make installed (Windows: `winget install ezwinports.make`, then reopen the terminal), use the shortcuts in the `Makefile`:

```powershell
make db-up       # start the Docker MySQL and wait until healthy
make dev         # server with auto-reload
make test        # unit tests (in-memory SQLite, no upstream calls)
make test-mysql  # tests that need the Docker MySQL
make eval        # tool, extraction and prompt evals (real upstream, costs API calls)
make demo        # acceptance calls (server must be running)
make help        # list all targets
```

Then open <http://127.0.0.1:8000/> for the chat page (streaming chat with a badge on each reply that used a tool). The after-sales extraction endpoint `POST /api/extract` has no UI; call it with curl (see the demo) or from `/docs`. The API docs are at `/docs`.

## Demo (acceptance)

With MySQL up (`make db-up`) and the server running on port 8000, from the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo.ps1
```

It prints the raw SSE for the three acceptance phrases (uses `curl.exe`, not the PowerShell `curl` alias), then runs the extraction call:

```powershell
# 1) "Where is my order 1001?" -> event: tool query_logistics running/done, then the streamed answer
curl.exe -s -N -X POST http://127.0.0.1:8000/api/chat/stream -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_logistics.json"

# 2) "What is your return policy?" -> query_faq hits the "return" FAQ
curl.exe -s -N -X POST http://127.0.0.1:8000/api/chat/stream -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_faq.json"

# 3) "How much is postage?" -> the FAQ keyword search misses (or the model asks a clarifying question first)
curl.exe -s -N -X POST http://127.0.0.1:8000/api/chat/stream -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_postage.json"

# 4) Structured extraction: order_id == "ORD-20261105-7781", request_type == "reissue"
curl.exe -s -X POST http://127.0.0.1:8000/api/extract -H "Content-Type: application/json" --data-binary "@scripts/payloads/extract.json"
```

## Tests and evals

```powershell
uv run pytest                              # unit tests (no real upstream calls)
uv run pytest -m mysql                     # tests that need the Docker MySQL (make db-up)
uv run pytest -m milvus                    # tests that need the Docker Milvus (make db-up)
uv run pytest -m gpu                       # tests that need the local BGE-M3 on CUDA
uv run python -m evals.run_tool_eval       # tool selection (first call only); exit 1 below 0.9 accuracy
uv run python -m evals.run_extract_eval    # extraction eval, calls the real upstream
uv run python -m evals.run_prompt_eval     # prompt behavior eval (full turns with tools), judged manually
uv run python -m evals.run_postage_probe   # runs "How much is postage?" 5 times, records the FAQ keyword
```

The evals use an in-memory SQLite database with the seed data, so they do not need Docker, but they do call the real upstream.

## Configuration (`.env`)

| Variable | Default (`.env.example`) | Meaning |
| --- | --- | --- |
| `LLM_BASE_URL` | `https://api.deepseek.com` | OpenAI-compatible base URL of the upstream. |
| `LLM_MODEL` | `deepseek-chat` | Model name sent to the upstream. |
| `LLM_API_KEY` | (empty) | API key for the upstream. Never logged, never committed. |
| `LLM_TEMPERATURE` | `0.3` | Sampling temperature. |
| `LLM_TIMEOUT` | `60` | Request timeout in seconds. |
| `LLM_STRUCTURED_OUTPUT_METHOD` | `function_calling` | How `/api/extract` obtains structured output: `function_calling`, `json_schema` or `json_mode`. |
| `LLM_EXTRA_BODY` | (unset) | Optional JSON object merged into the upstream request body (provider-specific options). |
| `HISTORY_TOKEN_BUDGET` | `2000` | Max tokens of conversation history sent to the model; older turns are trimmed. |
| `DATABASE_URL` | `mysql+aiomysql://cs:cs@127.0.0.1:3307/customer_service?charset=utf8mb4` | Async SQLAlchemy URL of the conversation and ticket database. |
| `TOOL_TIMEOUT_SECONDS` | `5` | Timeout of a single tool execution. |
| `TOOL_MAX_RETRIES` | `2` | Retries after a failed tool execution (0 disables). |
| `TOOL_MAX_RESULTS` | `10` | Max rows a search tool returns before reporting `truncated`. |
| `TOOL_MAX_CALLS_PER_TURN` | `3` | Max tool calls executed in one user turn; extra calls get an error result. |
| `SHOP_NAME` | `Acme Store` | Shop name used in the system prompt. |
| `AGENT_NAME` | `Ava` | Agent persona name used in the system prompt. |

### Why `LLM_EXTRA_BODY` disables thinking on DeepSeek V4

For DeepSeek V4 models (e.g. `deepseek-v4-flash`) the `LLM_EXTRA_BODY` line must be uncommented in `.env`.

The reference setup uses DeepSeek `deepseek-v4-flash` with

```
LLM_EXTRA_BODY={"thinking": {"type": "disabled"}}
```

Structured output via `function_calling` forces a specific tool with `tool_choice`. DeepSeek's
thinking mode rejects a forced `tool_choice`, so the extraction call would fail. Disabling thinking
through `extra_body` avoids that. Providers without a thinking mode do not need this variable.

## Switching the upstream

Only `.env` changes; no code changes. Use placeholder keys below; put your real key in your own `.env`.

**DeepSeek**

```
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-v4-flash
LLM_API_KEY=sk-...
LLM_STRUCTURED_OUTPUT_METHOD=function_calling
LLM_EXTRA_BODY={"thinking": {"type": "disabled"}}
```

**OpenAI GPT** (`json_schema` structured output works)

```
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=sk-...
LLM_STRUCTURED_OUTPUT_METHOD=json_schema
```

**Ollama** (local, no real key needed)

```
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen2.5:7b
LLM_API_KEY=ollama
LLM_STRUCTURED_OUTPUT_METHOD=function_calling
```

**Claude via Anthropic's OpenAI-compatible endpoint** (not verified in this chapter)

```
LLM_BASE_URL=https://api.anthropic.com/v1/
LLM_MODEL=<claude model name>
LLM_API_KEY=sk-...
LLM_STRUCTURED_OUTPUT_METHOD=function_calling
```
