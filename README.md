# E-Commerce Customer-Service Chat Backend (Chapter 1: Pure Chat)

A FastAPI + LangChain backend for an English-language e-commerce support agent.
It talks to any OpenAI-compatible upstream (`ChatOpenAI(base_url, model, api_key)`), keeps
per-session conversation memory with token-budget trimming, streams replies over SSE, and can
extract a structured after-sales ticket from free text.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Liveness check. |
| POST | `/api/chat/stream` | Body `{"session_id", "message"}`. SSE stream: `data: {"delta": "..."}` events, then `event: done` with `{"session_id": ...}`. On upstream failure an `event: error` is sent instead. |
| POST | `/api/extract` | Body `{"text": "..."}`. Returns an `AfterSalesTicket` JSON: `order_id`, `request_type`, `expected_solution`, `reason`, `missing_fields`. |

## Setup

```powershell
uv sync
Copy-Item .env.example .env
# then edit .env and set LLM_API_KEY (never commit .env)
```

## Run

```powershell
uv run uvicorn app.main:app --reload
```

Start the server from the repo root: `.env` is resolved relative to the working directory.

Or, with GNU make installed (Windows: `winget install ezwinports.make`, then reopen the terminal), use the shortcuts in the `Makefile`:

```powershell
make dev    # server with auto-reload
make test   # unit tests
make demo   # 3 acceptance calls (server must be running)
make help   # list all targets
```

Then open <http://127.0.0.1:8000/> for the chat page (streaming chat on the left, after-sales ticket extraction on the right). The API docs are at `/docs`.

## Demo (acceptance)

With the server running on port 8000, from the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo.ps1
```

It runs three calls (uses `curl.exe`, not the PowerShell `curl` alias):

```powershell
# 1) Streaming chat, turn 1: multiple `data:` delta events, ends with `event: done`
curl.exe -s -N -X POST http://127.0.0.1:8000/api/chat/stream -H "Content-Type: application/json" --data-binary "@scripts/payloads/turn1.json"

# 2) Same session, turn 2: the answer must mention size 42 (memory works)
curl.exe -s -N -X POST http://127.0.0.1:8000/api/chat/stream -H "Content-Type: application/json" --data-binary "@scripts/payloads/turn2.json"

# 3) Structured extraction: order_id == "ORD-20261105-7781", request_type == "reissue"
curl.exe -s -X POST http://127.0.0.1:8000/api/extract -H "Content-Type: application/json" --data-binary "@scripts/payloads/extract.json"
```

## Tests and evals

```powershell
uv run pytest                              # unit tests (no real upstream calls)
uv run python -m evals.run_extract_eval    # extraction eval, calls the real upstream
uv run python -m evals.run_prompt_eval     # prompt eval, calls the real upstream
```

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
