# E-Commerce Customer-Service Chat Backend (Chapter 5: Workflow + ReAct Agent)

A FastAPI + LangChain + SQLAlchemy (async) backend for an English-language e-commerce support agent.
It talks to any OpenAI-compatible upstream (`ChatOpenAI(base_url, model, api_key)`), stores
conversations in MySQL, lets the model call tools (orders, logistics, products, FAQ, tickets) in a
a LangGraph workflow (intent routing, forced retrieval, a ReAct agent), streams replies and tool progress over SSE, and can extract a structured
after-sales ticket from free text. Chapter 3 adds a knowledge base: policy documents and mined
conversation Q&A are chunked, embedded with BGE-M3 into Milvus, and retrieval over it feeds the answers (in chapter 5 the workflow's `retrieve` node calls it, not an agent tool).
Chapter 4 makes retrieval hybrid (BGE-M3 dense + Milvus BM25, RRF fusion, `bge-reranker-v2-m3` reranking,
product-category filter, query rewrite and synonym expansion), makes answers cite their evidence with `[n]`
markers, refuses when the evidence is weak (and logs the question for later), and adds a four-strategy
RAG eval with per-bucket Recall / MRR / Faithfulness numbers.
Chapter 5 runs chat through a LangGraph workflow: intent routing, forced retrieval with a confidence gate for
knowledge questions, a multi-step ReAct agent for business questions, fixed replies for complaints and chitchat,
a user-triggered ticket endpoint, and conversation state in a SQLite checkpointer.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Liveness check: `{"status": "ok", "knowledge": ...}`. `status` is always `"ok"`; `knowledge` is `ok` (Milvus reachable and holds vectors), `empty` (reachable but no vectors: run the chapter 3 setup steps), `unavailable` (Milvus down) or `not_loaded` (the store was not created in this process, e.g. `KB_PRELOAD=false`). |
| POST | `/api/chat/stream` | Body `{"conversation_id": null or int, "user_id": "...", "message": "..."}`. `conversation_id: null` starts a new conversation; an unknown or foreign conversation returns 404 before streaming. SSE frames: `event: conversation` `{"conversation_id"}` first, then any of `data: {"delta"}` (text) and `event: tool` `{"call_id", "name", "status": "running" or "done", "ok"}`, then (chapter 4, only when the turn used FAQ evidence) `event: citations` `{"citations": [{"n", "chunk_id", "section_path", "question"}]}`, and finally `event: done` `{"conversation_id"}`. On upstream failure an `event: error` `{"error"}` is sent instead of `done` and the turn is not saved. |
| GET | `/api/kb/chunks/{id}` | Chapter 4: the source behind a citation `[n]`: `{id, section_path, questions, answer, content_type, product_category, prev_chunk_id, next_chunk_id}`; 404 when the chunk does not exist or is not vectorized (`done`). |
| POST | `/api/extract` | Body `{"text": "..."}`. Returns an `AfterSalesTicket` JSON: `order_id`, `request_type`, `expected_solution`, `reason`, `missing_fields`. |

## Tools

| Tool | Purpose |
| --- | --- |
| `query_order` | Look up an order by order ID or phone number. |
| `query_logistics` | Shipping status and tracking events for an order. |
| `query_product` | Search products by keyword and/or category (max `TOOL_MAX_RESULTS` rows, then `truncated`). |
| `query_faq` | Hybrid search over the knowledge base. Chapter 4 contract: input `question` (the customer's question as asked, 1-300 chars, model numbers allowed) and optional `product_category`; output numbered evidence (see the chapter 4 section below). |
| `create_ticket` | Open a support ticket (`after_sales`, `complaint` or `inquiry`); only when the customer explicitly asks. |

Orders, logistics and products are deterministic mock data; tickets live in MySQL. FAQ answers come from the knowledge base (MySQL `knowledge_chunks` + Milvus), not from the chapter 2 MySQL `faq` table.
Handy inputs for trying them out:

- Orders `1001`-`1020`; the phone number is `"1380000"` + the order ID (order 1001 is `13800001001`). Order 1001 is always in transit.
- Order lookups are scoped to the requesting `user_id`. Orders `1001`-`1010` are shared demo orders that every user owns; `1011`-`1020` belong to `customer-a` (odd IDs) and `customer-b` (even IDs). Asking for someone else's order, by order ID or phone, gets the same `found: false` reply as an unknown order, so order IDs cannot be probed. Try `"user_id": "customer-a"` with order 1011.
- `electronics` has 14 products, so `Show me your electronics` shows the more-than-10 truncation.
- FAQ: `What is your return policy?` and `How much is postage?` both hit through the knowledge base (in chapter 2 the postage question missed on purpose; retrieval fixes it). Since chapter 4 questions with model numbers reach the tool too (`Can I take the Power Bank 20000mAh on a plane?`), and `Do you offer gift wrapping?` (not in the knowledge base) gets an explicit refusal with a ticket offer. Chapter 4 is English-only (knowledge base, questions and replies).

## Setup

```powershell
uv sync
Copy-Item .env.example .env
# then edit .env and set LLM_API_KEY (never commit .env)
make db-up    # start the Docker MySQL (schema and seed data are loaded from db/init)
# the container publishes host port 3307 (not 3306), so it does not clash with a local MySQL on 3306
```

## Chapter 3 setup (knowledge base)

Caches and temporary files stay off the C: drive: the uv cache (`F:/caches/uv`, `[tool.uv] cache-dir` in
`pyproject.toml`), the Hugging Face cache (`HF_HOME=F:/caches/huggingface`), the BGE-M3 model (`F:/models/bge-m3`) and
pytest's `tmp_path` (`--basetemp=.scratch/pytest` in the pytest `addopts`). Other tools still use `%TEMP%`, so set it for
the session before running `uv` / `pytest`: `$env:TEMP='F:\caches\tmp'; $env:TMP='F:\caches\tmp'`.

1. Start Docker Desktop first.
2. `make db-up` starts MySQL and Milvus Standalone (with its etcd and MinIO) and waits until both are healthy.
   Milvus is published on host port 19531 (gRPC/HTTP) and 9092 (health), so it does not clash with other Milvus instances on 19530/9091.
3. Download the BGE-M3 model into `F:/models/bge-m3` with `make kb-model`.
4. Check Milvus: `uv run python -c "from pymilvus import MilvusClient; print(MilvusClient(uri='http://127.0.0.1:19531').list_collections())"`
5. `make kb-init-db` creates the knowledge tables. Required when upgrading a chapter 2 database: `db/init` only runs on a
   fresh MySQL volume. Until it has run, `/api/kb/*` answers 503 "Knowledge tables are missing" and the CLI exits with code 5.
6. `make kb-build` chunks `data/kb` into `knowledge_chunks` (pending).
7. `make kb-vectorize` embeds the pending chunks into Milvus. Until then `query_faq` finds nothing: `/health` reports
   `"knowledge": "empty"` and the server logs a warning at startup.

The new `.env` variables (`MILVUS_URI`, `KB_*`, `EMBEDDING_*`) are documented in `.env.example`.

## Chapter 3: knowledge base

### Architecture

```mermaid
flowchart LR
  M[data/kb/*.md + manual entries] --> C[chunker<br/>heading sections, tables atomic]
  H[conversations] --> MN[mining<br/>LLM extract, privacy guard, dedup]
  MN --> C
  C -->|pending| MY[(MySQL knowledge_chunks<br/>source of truth)]
  MY -->|vectorize: batch of 32| E[BGE-M3 on GPU]
  E --> MV[(Milvus collection knowledge<br/>id + 1024-d vector, COSINE HNSW)]
  MY -->|status done| MY
  Q[query_faq / POST /api/kb/search] --> E
  E -->|top_k, KB_MIN_SCORE floor| MV
  MV -->|chunk ids| MY
  MY -->|question, answer, category| Q
```

MySQL is the source of truth (`pending` -> `done`, `vector_id = str(id)`); Milvus only stores the chunk id and the vector.
Vectorizing is idempotent by primary key and resumable: interrupt it at any point (Ctrl+C, crash) and run it again, it
only embeds what is still `pending`. `status` reconciles the two stores (`consistent` means pending 0 and done == Milvus count).

### Commands

| Command | What it does |
| --- | --- |
| `make kb-init-db` | Create the knowledge tables on the running MySQL (skips existing ones). |
| `make kb-model` | Download BGE-M3 into `F:/models/bge-m3`. |
| `make kb-preview` | Dry run: list materials with chunk counts (no database). |
| `make kb-build` | Add new chunks from `data/kb` materials and manual entries to `knowledge_chunks` as `pending`. It only adds: after editing or removing a material it reports "N chunk(s) no longer match any material"; run `make kb-rebuild` to remove them. |
| `make kb-vectorize` | Embed pending chunks into Milvus (`--limit N` on the CLI stops after N chunks to simulate an interruption). |
| `make kb-status` | MySQL / Milvus reconciliation (`total, pending, done, key clauses, milvus, consistent`). When nothing is pending but `done` differs from the Milvus count, it suggests `make kb-rebuild` (vectorizing cannot fix that). |
| `make kb-mine` | Seed history once, mine conversations (real LLM calls), dedupe, promote, vectorize. |
| `make kb-rebuild` | Drop Milvus and `knowledge_chunks`, rebuild everything (staging tables are kept, kept mined rows are re-promoted). |
| `make eval-kb` | Retrieval eval (Recall@k, MRR) and `KB_MIN_SCORE` sweep. |
| `make eval-kb-mining` / `make eval-kb-dedup` | Mining prompt eval / dedup threshold probe. |
| `make eval-tool` | Tool-selection eval. (The ch01 prompt-behavior eval was removed with `ChatService` in ch09; live behavior is covered by `make eval-rag` / `make eval-run`.) |

The CLI is `uv run python -m app.knowledge.cli {preview [--show FILE]|build|vectorize [--limit N]|status|seed-history|mine [--seed]|rebuild --yes}`.
Exit codes: 0 ok, 1 unexpected error or MySQL down, 2 usage error (including `preview --show` of a missing or invalid file),
3 another knowledge-base task is running, 4 Milvus unreachable, 5 knowledge tables missing (run `make kb-init-db`).
Tests: `uv run pytest` (unit), `make test-kb-real` = `uv run pytest -m "mysql or milvus or gpu"` (needs Docker and the GPU;
the real-backend pipeline test uses a throwaway MySQL schema and a temporary Milvus collection, never the dev data).

### The `/kb` admin page

Open <http://127.0.0.1:8000/kb> (server must be running). Sections: Overview (counts and the consistency badge),
Source materials (chunk counts, preview, **Add new chunks** — only adds; it reports chunks of edited or removed files, which **Rebuild everything** removes), Manual entry (paste a Markdown entry, preview its chunks, add it),
Conversation mining (seed history, run mining, show staging rows), Vectorization (**Vectorize pending** with an optional limit,
**Rebuild everything**), and a search box for self-testing retrieval (the same call as `POST /api/kb/search {"query", "top_k"}`).
The page is driven by `/api/kb/*` (`status`, `materials`, `build`, `vectorize`, `manual`, `seed-history`, `mine`, `staging`, `search`, `rebuild`).

Acceptance (see `dev-notes/ch03-demo-output.txt`): asking `邮费是多少` or `How much is postage?` is answered from the knowledge base (chapter 3: via `query_faq`; chapter 5: the `retrieve` node) and the answer
states 4.99 USD with free delivery over 50 USD; `POST /api/kb/search {"query": "postage"}` returns the delivery-charges chunk first.
After an interrupted rebuild or vectorize, `make kb-status` shows `pending > 0, consistent no`; one **Vectorize pending** click
(or `make kb-vectorize`) brings it back to `pending 0, consistent yes`.

### Known limitations

- New messages in a conversation that was already mined are not re-mined; each conversation is mined once.
- `/kb` and `/api/kb/*` have no authentication (admin tooling for local use; do not expose the port).
- ~~Retrieval is dense-only~~ Resolved in chapter 4: hybrid dense + BM25 retrieval with RRF fusion and a cross-encoder reranker (see below).
- The mining privacy guard is a strict heuristic: it errs on the side of discarding Q&A that look like they contain personal data.
- (Chapter 3 only; `KB_MIN_SCORE` is deprecated since chapter 4, which gates on the rerank score `KB_RERANK_MIN_SCORE`.) The `KB_MIN_SCORE=0.45` floor is a trade-off: a few off-topic queries still pass (`store pickup`, `weather forecast`, `price match` in the eval) and 2 of 40 rephrased in-KB queries are dropped (`too small`, `smashed in transit`). The eval sweep recommends 0.48 for stricter blocking at the same in-KB recall.
- Mining assumes a single runner: a second `mine` is rejected as busy within one process (the API server or one CLI run). The lock is per process, so don't run CLI and API mining at the same time.
- Conversations of the eval harness (`user_id` `eval-user`) are never mined.

## Chapter 4 upgrade (from a chapter 3 setup)

Same off-C: rules as chapter 3 (set `$env:TEMP='F:\caches\tmp'; $env:TMP='F:\caches\tmp'` first). The Milvus collection schema
changed (a BM25 sparse field and `product_category`), so the knowledge base must be rebuilt once:

1. `make db-up` (MySQL and Milvus healthy).
2. `make kb-model` downloads `BAAI/bge-reranker-v2-m3` into `F:/models/bge-reranker-v2-m3` (it re-checks BGE-M3 too; files already there are not downloaded again).
3. `make kb-init-db` creates the chapter 4 tables (`low_confidence_questions`, `faith_cases`) and adds the
   `knowledge_chunks.product_category` column; it skips what exists and is safe to repeat.
4. `make kb-rebuild` drops the old collection and `knowledge_chunks` and rebuilds everything (including the new chapter 4
   product guides and specifications) with the new schema; `make kb-status` should then show `pending 0, consistent yes`
   (the dev KB has 106 chunks). `make kb-build` alone is not enough: the old collection has no BM25 field.
5. Copy the chapter 4 block of `.env.example` into `.env` (all values have working defaults).

## Chapter 4: hybrid retrieval, reranking, citations and evals

### Architecture

```mermaid
flowchart LR
  U[user message] --> CS[ChatService]
  CS -->|model decides to call| T[query_faq<br/>question + product_category?]
  T --> P[RetrievalPipeline]
  P --> RW[rewrite LLM<br/>colloquial -> standard question]
  RW --> SY[synonym table<br/>expands the BM25 query only]
  SY --> HS[Milvus hybrid_search<br/>dense Top-50 + BM25 Top-50<br/>filter: product_category<br/>RRF k=60 -> 50]
  HS --> MY[(MySQL done rows)]
  MY --> RR[bge-reranker-v2-m3<br/>-> Top-10]
  RR -->|top1 < threshold| LOW[insufficient evidence]
  RR --> ORD[edge ordering + numbers n]
  ORD --> T
  T --> CS
  CS --> SC[self-check LLM<br/>useful? reason]
  SC -->|false| REF[refuse + log self_check]
  LOW --> REF2[refuse + log retrieval_low_conf]
  SC -->|true| GEN[final answer with n markers]
  GEN -->|SSE citations event| FE[chat page]
```

- The main model still decides per turn whether to call `query_faq`; order, logistics and product lookups never run retrieval.
- `RetrievalPipeline` is shared by `query_faq`, `POST /api/kb/search` and the eval. The four strategies (`dense`, `bm25`,
  `hybrid`, `hybrid_rerank`) differ only in recall / fusion / rerank; production uses `hybrid_rerank`, and only it has the
  confidence gate (top-1 rerank score below `KB_RERANK_MIN_SCORE` means "no reliable evidence").
- The BM25 route uses Milvus' built-in `english` analyzer (lower-case, stemming, stop words), so `k8` matches `K8` and
  `20000mAh` stays one token. Synonyms (`data/kb/synonyms.json`) are appended to the BM25 query only; each chunk is stored once.
- Edge ordering: after reranking `r1 >= r2 >= ... >= r10` the evidence is laid out `r1, r3, r5, r7, r9, r10, r8, r6, r4, r2`
  (strongest first and last, weakest in the middle) and numbered 1-10 in that order. Several `query_faq` calls in one turn
  are renumbered so every `n` is unique within the turn.
- Failures: a rewrite or self-check failure falls back (raw question / treated as useful) with a warning; a reranker or
  Milvus failure is a tool error ("The lookup service is temporarily unavailable."), never a silent downgrade and never a
  low-confidence entry. `/health` reports `knowledge: unavailable` when the reranker did not load.

### `query_faq` contract

Input: `question` (the customer's question as asked, in English, 1-300 characters, digits and model numbers allowed; do
not reduce it to keywords) and optional `product_category` (`electronics`, `apparel`, `home`, `beauty`, `sports`, `books`;
the filter always includes `general` chunks). Output:

```json
{"ok": true, "evidence": "sufficient", "standard_question": "...",
 "items": [{"n": 1, "question": "...", "answer": "...", "section_path": "...", "chunk_id": 615}]}
{"ok": true, "evidence": "low_confidence", "standard_question": "...", "top_score": 0.01, "threshold": 0.05,
 "items": [], "message": "No reliable FAQ evidence."}
```

The order of `items` is the edge-ordered order and `n` is the citation number. The chapter 2 / 3 keyword contract is gone.

### Answers, citations and refusals

- Sentences that use FAQ evidence end with `[n]`; only numbers from this turn's evidence are allowed. Before `done` the
  stream sends `event: citations` with `{"citations": [{"n", "chunk_id", "section_path", "question"}]}` (every number the
  model saw this turn); `GET /api/kb/chunks/{chunk_id}` returns the source text and section path behind a marker.
- With sufficient evidence a self-check LLM judges, per `query_faq` call, whether the evidence answers that sub-question.
  Low confidence or `useful=false` makes the model refuse that part explicitly (no guessing from general knowledge, no
  `[n]`) and offer a support ticket; the other parts of a multi-question turn are still answered.
- Each refusal logs the customer's raw words to `low_confidence_questions` with `source` `retrieval_low_conf` (reason:
  top-1 rerank score vs. threshold and the standard question) or `self_check` (the self-check's reason), at most one row
  per source per turn, written only when the turn completes. Eval runs never write to this table.
- The system prompt forbids promises: policy time frames may be quoted, but no specific refund or delivery dates, no
  guarantees, compensation, discounts or stock / restock dates.
- `/kb`: the search box has a strategy switch and shows the dense / BM25 / RRF / rerank score of every hit.

### Commands

| Command | What it does |
| --- | --- |
| `make kb-model` | Download BGE-M3 and `bge-reranker-v2-m3` into `F:/models`. |
| `make kb-init-db` | Create the chapter 3 + 4 tables and add `knowledge_chunks.product_category` (skips what exists). |
| `make kb-build` / `make kb-rebuild` | As in chapter 3; `kb-rebuild` is required once after upgrading (new collection schema). `kb-build` only adds chunks and never updates the `product_category` of existing ones: after changing a category marker in a material run `make kb-rebuild`. |
| `make eval-rag` | Four-strategy RAG eval over `evals/rag_cases.jsonl` (191 cases, buckets A policy / B model number / C colloquial / D out of KB / E multi-question); writes `evals/reports/rag-<timestamp>.md` + `.json`. Flags (call the module directly): `uv run python -m evals.run_rag_eval --strategies dense,hybrid_rerank --buckets A,D --no-generation --limit N --concurrency 4`. Needs MySQL, Milvus, the GPU and the upstream; `hybrid_rerank` fabrications are upserted into `faith_cases`. |
| `make eval-rag-cases` | Validate the eval-set labels against the knowledge base (ids, bucket sizes, every `expect` matches a `done` chunk). |
| `make eval-rewrite` | Query-rewrite prompt eval on the tuned and held-out sets (target pass rate >= 90% each). |

### Eval results

Full run of 2026-11-16 at the calibrated `KB_RERANK_MIN_SCORE=0.05` (191 cases, judge = main model `deepseek-v4-flash`,
0 rewrite fallbacks, 0 errors; full report in `dev-notes/ch04-eval-report.md`). Retrieval columns cover the 161 in-KB
cases (A/B/C/E); D refusal covers the 30 out-of-KB cases. The confidence gate applies to `hybrid_rerank` only.

| Strategy | R@5 | R@10 | MRR | Faithfulness | Citation valid | D refusal | False refusal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `dense` | 98.8% | 100.0% | 0.974 | 99.2% | 100.0% | 100.0% | 5.0% |
| `bm25` | 90.7% | 96.3% | 0.887 | 98.4% | 100.0% | 100.0% | 10.7% |
| `hybrid` | 97.5% | 99.4% | 0.924 | 99.2% | 100.0% | 100.0% | 5.0% |
| `hybrid_rerank` | 100.0% | 100.0% | 0.987 | 98.5% | 100.0% | 100.0% | 6.4% |

- B bucket (model numbers): `bm25` Recall@10 is 100.0%, the same as `dense` (acceptance 2).
- `dense` already reaches Recall@10 100% on this 106-chunk knowledge base, so at k=10 the eval set cannot separate the
  strategies: compare them on R@5 and MRR. `hybrid_rerank`'s gain shows in R@5 (100.0% vs 98.8%), MRR (0.987 vs 0.974)
  and rank-1 hits. Plain `hybrid` is below `dense`: BM25 noise pulls
  weak matches into the RRF list, and the reranker removes it.
- Threshold sweep (hybrid_rerank): at 0.05 the gate blocks 76.7% of D cases with 1.9-2.5% false refusals over three runs
  (one retrieval-only run gave 73.3% / 1.9%, because the rewrite is not deterministic); 0.30 blocks 90.0% with about 9%.
  Out-of-KB questions about products that are in the KB (e.g. the power bank's wattage) score up to 0.73, so the gate
  alone cannot block them; the self-check does (D refusal 100% end to end). Lowering the gate from 0.30 to 0.05 cut
  `hybrid_rerank`'s end-to-end false refusal from 9.9% to 6.4% (two full runs).
- These numbers are in-sample: `KB_RERANK_MIN_SCORE`, the synonym groups and the rewrite prompt were tuned on the same
  191 cases, so expect somewhat lower figures on unseen questions.
- The report header counts rewrite fallbacks and self-check fail-opens (failed or timed-out self-check calls, which
  count every lookup as useful); a non-zero fail-open count means some D refusals in that run were not tested.
- Not retrieved: in 22-23 cases the main model did not call `query_faq` (it asked for an order number or used
  `query_product`); they are left out of the generation denominators.

### Configuration (chapter 4)

| Variable | Default | Meaning |
| --- | --- | --- |
| `KB_DENSE_TOP_K` / `KB_SPARSE_TOP_K` | `50` / `50` | Candidates from the dense and the BM25 route. |
| `KB_RRF_K` | `60` | RRF constant. |
| `KB_FUSION_TOP_K` | `50` | Candidates kept after fusion and sent to the reranker. |
| `RERANK_TOP_K` | `10` | Evidence items after reranking (renamed in chapter 7; the old name `KB_RERANK_TOP_K` still works). |
| `KB_RERANK_MIN_SCORE` | `0.05` | Confidence gate on the top-1 rerank score (0-1), calibrated by `make eval-rag` (2026-11-16 sweep): the gate blocks 76.7% of out-of-KB (D) questions with 2.5% false refusals; the rest of D is caught by the self-check. |
| `RERANKER_MODEL_NAME` / `RERANKER_MODEL_DIR` | `BAAI/bge-reranker-v2-m3` / `F:/models/bge-reranker-v2-m3` | Reranker (fp16 on `cuda:0`, loaded in the API process; with `KB_PRELOAD=true` at startup). |
| `KB_SYNONYMS_FILE` | `data/kb/synonyms.json` | Synonym groups for BM25 query expansion. |
| `KB_TOOL_TIMEOUT_SECONDS` | `20` | Timeout of one `query_faq` call (rewrite + retrieval + rerank). A timed-out `query_faq` is not retried (a Milvus connection error still is). |
| `KB_REWRITE_TIMEOUT_SECONDS` | `5` | Timeout of the query-rewrite LLM call; on timeout (or any failure) the original question is searched. |
| `KB_SELF_CHECK_TIMEOUT_SECONDS` | `10` | Timeout of the self-check LLM call; on timeout (or any failure) every FAQ lookup counts as useful (fail open). |
| `JUDGE_MODEL` | (empty = `LLM_MODEL`) | Faithfulness judge of `make eval-rag`. |
| `KB_TOP_K`, `KB_MIN_SCORE` | | Deprecated (chapter 3 dense-only); kept so old `.env` files still load. |

### Known limitations (chapter 4)

- Every FAQ turn costs two extra LLM calls (rewrite and self-check), roughly 1-2 s more latency. They are bounded by
  `KB_REWRITE_TIMEOUT_SECONDS` / `KB_SELF_CHECK_TIMEOUT_SECONDS`.
- At `KB_RERANK_MIN_SCORE=0.05` the gate blocks only part of the out-of-KB questions (76.7% of D); the rest rely on the
  self-check, which fails open by design (spec 8.1: a broken self-check never refuses an answerable question). When the
  self-check LLM fails or times out, such questions are answered from weak evidence; fail-opens are logged at WARNING
  (`self-check failed ...` / `self-check returned no verdict ...`) and counted in the `make eval-rag` report header.
- `make kb-build` never updates the `product_category` of existing chunks; changing a category marker needs `make kb-rebuild`.
- The eval numbers are in-sample (threshold, synonyms and rewrite prompt were tuned on the same 191 cases).
- An empty or missing Milvus collection makes `query_faq` return "The lookup service is temporarily unavailable."
  (not a low-confidence refusal), so an unbuilt KB never fills the low-confidence pool.
- The faithfulness judge defaults to the same model as the one under test (`JUDGE_MODEL` empty), so it can share its blind spots.
- Satisfaction feedback (thumbs up / down) is front-end only: nothing is stored or sent to the server.
- `faith_cases` has no admin page: rows are written by `make eval-rag`, statuses are changed in SQL for now.
- The rewriter may drop a stated duration or product type from the question (held-out rewrite case TX-900).
- Regional-delivery labelling is lenient: the chunker splits the regional delivery fees table into 7 chunks and the eval accepts any of them as a hit, so recall on those cases is slightly optimistic.
- The rewrite only sees the current sentence (no coreference or multi-turn rewriting).
- Retrieval, questions and answers are English-only.

## Chapter 5: LangGraph workflow and ReAct agent

`POST /api/chat/stream` now runs a LangGraph `StateGraph` instead of the single tool round of chapters 2-4. Every turn
classifies the intent first, then takes exactly one of four exits; only the business exit lets the model choose tools.

### Architecture

```text
user message
  -> resolve_reference            (pass-through for now: the message is used as is)
  -> classify_intent              (one LLM call, structured output, INTENT_TIMEOUT_SECONDS; failure -> unknown)
  -> route
       knowledge  (product_inquiry, refund_return)
         -> retrieve              (forced: the hybrid_rerank RetrievalPipeline always runs, no tool decision)
         -> confidence_gate       strong -> agent_llm (answers from the numbered evidence, [n] + citations event)
                                  weak   -> fallback_reply (fixed refusal + options human/ticket, low-confidence row)
       business   (logistics, order, after_sales, unknown)
         -> agent_llm <-> agent_tools   ReAct loop: query_order, query_logistics, query_product, offer_human_options
                                        stops on an answer, MAX_AGENT_STEPS or AGENT_TOKEN_BUDGET
       complaint  -> complaint_reply   (fixed apology + options human/ticket; no ticket is created)
       chitchat   -> chitchat_reply    (fixed greeting, no LLM call after classification)
  -> log_turn                     (persists the turn, emits citations / options, logs one "turn ..." line)

state:   AsyncSqliteSaver checkpointer (CHECKPOINT_DB_PATH), thread_id = conversation_id
tickets: POST /api/conversations/{id}/tickets, only when the user clicks "ticket" on the chat page
```

### Routing (four exits)

| Exit | Intents | What runs | LLM calls after classification | Stream |
| --- | --- | --- | --- | --- |
| knowledge | `product_inquiry`, `refund_return` | forced retrieval, confidence gate, then the agent answers from the evidence (or the fixed fallback when the gate is weak) | 1 (0 on fallback) | deltas, `citations` (or `options` on fallback) |
| business | `logistics`, `order`, `after_sales`, `unknown` | ReAct agent with the order / logistics / product tools, multi-step | 1 per step, up to `MAX_AGENT_STEPS` | `tool` running/done, deltas, `options` if the agent offers a human |
| complaint | `complaint` | fixed apology | 0 | one delta, `options` `["human","ticket"]` |
| chitchat | `chitchat` | fixed greeting | 0 | one delta |

- The `options` event drives the chat page buttons: "human" is a front-end simulated handoff, "ticket" calls
  `POST /api/conversations/{conversation_id}/tickets` (body `{"user_id": ...}`); the offer is consumed on success, so an
  immediate second call returns 409; `"existing": true` only happens when a later turn offers the button again and the
  conversation already has an open ticket. A complaint never creates a ticket by itself.
- Server log (logger `app.graph`, INFO, set up in `app/main.py`): one `node=<name> conversation=<id>` line per node and a
  `turn conversation=... intent=... route=... trace=... gate=... top_score=... agent_steps=... agent_tokens=...
  stop_reason=... tools=... options=... latency_ms=...` summary per turn. Neither contains user text or tool results.

### Commands

| Command | What it does |
| --- | --- |
| `uv run python scripts/ch05_bare_loop.py` | Warm-up: the same ReAct loop written by hand with no framework (tool call -> result -> next call), to compare with the LangGraph version. Costs API calls. |
| `make eval-intent` | Intent-classification eval over the labelled set; writes `evals/reports/intent-<timestamp>.md` (accuracy, per-intent precision / recall, confusions). Costs API calls. |
| `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo_ch05.ps1` | The chapter 5 acceptance calls on their own (also run at the end of `make demo`). |

### Configuration (chapter 5)

| Variable | Default | Meaning |
| --- | --- | --- |
| `CHECKPOINT_DB_PATH` | `data/checkpoints.sqlite` | SQLite file of the LangGraph checkpointer (created on startup). |
| `MAX_AGENT_STEPS` | `5` | Maximum agent LLM calls in one turn; the last allowed step must answer without tools (`stop_reason=max_steps`). Renamed in chapter 7; the old name `AGENT_MAX_STEPS` still works. |
| `AGENT_TOKEN_BUDGET` | empty (derived) | Token budget of the agent in one turn; once spent the next step must answer (`stop_reason=token_budget`). Since chapter 7, empty means `MAX_AGENT_STEPS` × `MODEL_CONTEXT_WINDOW` (only a runaway guard); a set value still wins. |
| `INTENT_TIMEOUT_SECONDS` | `8` | Timeout of the intent-classification call; on timeout or any failure the intent is `unknown` (business exit). |

`SHOP_NAME` / `AGENT_NAME` (from chapter 2) are used in the fixed chitchat greeting.

### Demo (chapter 5)

With the server running (`uv run uvicorn app.main:app --port 8000`, KB vectorized, models on the GPU), run
`scripts/demo_ch05.ps1` on its own, or `make demo` for every chapter. Payloads are in `scripts/payloads/ch05_*.json`:

1. `Can I return an opened item?` -> knowledge exit; the server log shows `node=retrieve` and `gate=strong`.
2. `订单 1001 的物流到哪了` -> business exit; `event: tool` `query_logistics` running/done, then the answer.
3. `我要投诉` -> the fixed complaint reply and `event: options` `["human","ticket"]`; the script counts `tickets` rows
   before and after (unchanged), then calls the ticket endpoint with the streamed `conversation_id` (HTTP 200, +1 row).
4. `Hi there!` -> the fixed greeting as the only delta; log `agent_steps=0`.
5. `My phone number is 13800001001. Where is the parcel of my order?` -> `query_order` (by phone), then
   `query_logistics` with the order id from that result; log `agent_steps=3`, `tools=query_order,query_logistics`.

Captured output with the matching server log lines: `dev-notes/ch05-demo-output.txt`.

### Known limitations (chapter 5)

- Intent and reference resolution are minimal: one classification call per turn, and `resolve_reference` passes the
  message through unchanged (no rewriting of "that order" and the like; only the agent sees the history).
- The intent eval is in-sample: the prompt was tuned on the same labelled set, so its 100% accuracy says little about
  unseen phrasing. Shop-wide policy questions (postage, delivery-time policy, payment methods, invoices, warranty) are
  routed to `product_inquiry` (the "product and shop policy" intent), so `How much is postage?` is retrieved from the
  knowledge base; a product's price / stock stays `order`.
- The confidence gate is minimal: a single threshold on the top-1 rerank score (`KB_RERANK_MIN_SCORE`); the chapter 4
  self-check is not part of the knowledge exit.
- Human handoff is simulated in the front end (a timer and a canned message); nothing reaches a real agent.
- Conversation locks are per process (an in-memory lock per conversation): with several workers, two requests for the
  same conversation can interleave.
- Checkpoints are never pruned (each super-step stores the full `messages` list, so `data/checkpoints.sqlite` grows with
  conversation length) and the per-conversation lock dict is never evicted (single-process app).

## Chapter 7: three-layer conversation context

Each turn the `prepare_context` node splits the conversation into layer 1 (recent turns, raw), layer 2 (older turns,
rule-truncated: user text kept, replies cut to 60 chars, large tool results reduced to one line) and layer 3 (summary
segments written in the background into `conversation_summaries`). The token budget is derived from
`MODEL_CONTEXT_WINDOW` at startup (`budget self-check ...` log line). When layer 1 is over budget its oldest whole turns
move to layer 2 (`层1 降级 ...`); when layer 2 is over budget a summary is scheduled without blocking the reply
(`summary trigger / start / done / failed ...`). The chat page has a conversation sidebar
(`GET /api/conversations`, `GET /api/conversations/{id}/messages`).

### Upgrade (from a chapter 6 setup)

```powershell
make db-migrate-ch07   # adds summary / summary_upto_msg_id / layer1_from_msg_id to conversations and creates conversation_summaries (idempotent)
make ctx-reset         # deletes data/checkpoints.sqlite*: chapter 6 checkpoints are incompatible, run once with the server stopped
```

### Logs

`log/app.log` (rotating, 10 MB x 5; directory from `LOG_DIR`). One line contains user text on purpose: `history_ctx`
(every turn, the layered view). `model_ctx` (before every agent model call) logs only the context's shape — summary
length, layer sizes, and each message's role, token count and tool names — never the prompt text (changed in ch09; the
full prompt of each call is in the Langfuse trace). Both are on the `app.context` logger. `Select-String model_ctx log/app.log` / `Select-String history_ctx log/app.log` find them.

### Demo (chapter 7)

`make demo-ch07` starts and stops its own servers on `DEMO_PORT` (default 8017, so a dev server on 8000 can keep
running), each segment with its own `LOG_DIR` and checkpoint file under `.scratch/ch07-demo/`, and writes
`dev-notes/ch07-demo-output.txt`. Turns are in `scripts/payloads/ch07_turns.json`. Costs API calls (about 60 turns).

1. Default config: 22 turns in one conversation, no layer-1 demotion, no summary, no error event.
2. Small demo window, which makes the cascade visible within a few dozen turns:

   ```text
   MODEL_CONTEXT_WINDOW=18000 MAX_OUTPUT_TOKENS=2000 MAX_USER_INPUT_TOKENS=2000
   MAX_AGENT_STEPS=3 TOOL_RESULT_MAX_TOKENS=1200 RERANK_TOP_K=5
   ```

   Startup logs history 5100 / layer 1 3570 / layer 2 1530. Turn 1 gives an order number and a request; the script keeps
   chatting (at most 40 turns) until `层1 降级`, `summary trigger` and `summary done 第1段` appear, then asks
   「最开始那个订单后来怎么说」 and checks the reply names the order and the request.
   Non-blocking check (user decision 2026-11-20: "the triggering turn keeps running"): the turn logs graph / context
   lines between `summary start` and `summary done`, and its `latency_ms` is no higher than the slowest earlier turn
   without a summary running. Whether the summary finishes before or after the reply does not matter.
3. `model_ctx` / `history_ctx` excerpts from the segment 2 log.

### Configuration (chapter 7)

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_CONTEXT_WINDOW` | `64000` | Model context window the budget is derived from. |
| `MAX_OUTPUT_TOKENS` / `MAX_USER_INPUT_TOKENS` | `2000` / `2000` | Output reserve per call (`max_tokens`) and input cap (longer messages get 422). |
| `TOOL_RESULT_MAX_TOKENS` | `1200` | Peak size of one tool result in the per-turn peak. |
| `HISTORY_TARGET_TURNS` | `20` | Turns the history window aims to hold. |
| `MAX_AGENT_STEPS` / `RERANK_TOP_K` | `5` / `10` | New names of `AGENT_MAX_STEPS` / `KB_RERANK_TOP_K` (the old names still work). |
| `SUMMARY_MAX_CHARS` / `SUMMARY_TIMEOUT_SECONDS` | `800` / `20` | The limit is stated in the summary prompt; a summary longer than this (or than its input) is rejected (`summary failed reason=too_long`; an empty output logs `reason=empty`). |
| `SYSTEM_PROMPT_TOKENS_EST` | `2500` | Estimated tokens of the system prompt plus tool definitions in the fixed overhead; the startup `budget self-check` warns when the measured value is more than 20% off. |
| `EVIDENCE_TOKENS_PER_ITEM` | `250` | Estimated tokens per knowledge evidence item (× `RERANK_TOP_K` in the fixed overhead). |
| `SUMMARY_INJECT_SEGMENTS` / `SUMMARY_INJECT_MAX_TOKENS` | `3` / `600` | The injected summary is the newest segments up to this count, oldest dropped first while over the token cap; the cap is part of the fixed overhead. |
| `SAFETY_MARGIN_TOKENS` | `950` | Safety margin in the fixed overhead. |
| `LAYER2_REPLY_CHARS` / `LAYER2_TOOL_INLINE_TOKENS` | `60` / `80` | Layer 2: characters kept of an old reply (then `…`); tool results up to this many tokens stay inline, larger ones become one line. |
| `SUMMARY_MODEL` | empty | Model for summaries on the same upstream; empty means `LLM_MODEL`. |
| `TOKEN_CHARS_PER_TOKEN` | `3.0` | Divisor of the single token estimate (`app/memory/tokens.py`), calibrated by `make eval-tokens`. |
| `LOG_DIR` | `log` | Directory of `app.log`. |

`HISTORY_TOKEN_BUDGET` is deprecated (a WARNING at startup if set).

## Chapter 9: observability and the data flywheel

Every chat turn is traced in a self-hosted Langfuse (v4, data stays on this machine). Tracing is a side channel: when
Langfuse is off, unreachable or failing, only a WARNING is logged and chat, evals and the flywheel carry on. Questions
the knowledge base cannot answer confidently (a low evidence confidence, with a snapshot of the top retrieved chunks) and
answers a user rates thumbs-down land in a pool; a background flywheel normalizes each question, merges it into an
existing gap or opens a new one in `review_queue` (status `待审`), and a reviewer approves a gap with an answer that is
written into the knowledge base and vectorized. A retrieval-only eval run is then queued in the background and recorded in
`eval_runs`. The retrieval segment uses only the local vectors and reranker (no query rewrite, no API calls; recorded as
`"rewrite": false` in the run's metrics). The review console is the `/review` page (queue, detail with the original wording and retrieval snapshot,
approve / reject, eval history).

```powershell
make lf-up                # self-hosted Langfuse on http://localhost:3100 (keys and bootstrap come from .env, see .env.example "Langfuse")
make db-migrate-ch09      # review_queue, eval_runs and the snapshot / match columns (run once: a second run fails, the tables already exist)
make lf-tokens            # token spend by intent read back from Langfuse (ARGS="--days 30" widens the window)
make eval-flywheel        # normalize + dedup prompt eval
make eval-trend           # eval_runs history with up/down marks against the previous run of the same kind
make flywheel-backfill    # process every unmatched low-confidence question (needs MySQL, GPU; costs API calls)
make demo-ch09            # end-to-end acceptance demo, see below
```

### Demo (chapter 9)

`make demo-ch09` starts and stops its own server on `DEMO_PORT` (default 8017) and writes
`dev-notes/ch09-demo-output.txt`. It writes to the dev database on purpose (one knowledge row, one queue status change, one
`eval_runs` row) and costs API calls; it needs Docker (MySQL, Milvus), Langfuse (`make lf-up`) and the GPU models.

Each rerun needs a fresh out-of-KB question, because step 3 approves the previous one into the knowledge base:
`powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo_ch09.ps1 -GapQuestion "..." -ApprovedAnswer "..." -Fact "..."`
(`make demo-ch09` only has the defaults of the first run).

1. An out-of-KB question gets the fallback reply.
2. The flywheel puts it in the pending queue (found by the original wording in the detail, not the normalized text).
3. Approve with a short answer carrying a distinctive fact (written to the KB, vectorized).
4. A retrieval-only eval run lands in `eval_runs`.
5. The same question in a new conversation is answered with the approved fact.
6. A thumbs-down on a different answer shows up in the pending queue.
7. `make lf-tokens` and 8. `make eval-trend` (at least two runs: the full one and the retrieval-only one).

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
make test-kb-real # tests that need Docker MySQL, Milvus or the GPU
make eval        # tool, extraction and prompt evals (real upstream, costs API calls)
make demo        # acceptance calls, ch02 to ch05 (server must be running)
make eval-intent # intent-classification eval (real upstream, costs API calls)
make help        # list all targets
```

Then open <http://127.0.0.1:8000/> for the chat page (streaming chat with a badge on each reply that used a tool). The after-sales extraction endpoint `POST /api/extract` has no UI; call it with curl (see the demo) or from `/docs`. The API docs are at `/docs`.

## Demo (acceptance)

With MySQL up (`make db-up`) and the server running on port 8000, from the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo.ps1
```

The script ends with a chapter 3 section (needs the KB built and vectorized, and BGE-M3 on the GPU): the Chinese postage question (`scripts/payloads/chat_postage_zh.json`), `How much is postage?` again, `POST /api/kb/search` (`scripts/payloads/kb_search_postage.json`) and `GET /api/kb/status`. Note that the headline `postage` query scores 0.491 against the `KB_MIN_SCORE` floor of 0.45, so it passes with little margin (chapter 3 numbers; chapter 4 retrieval no longer uses that floor).

The chapter 4 section (needs the KB rebuilt with the chapter 4 schema and both models on the GPU) runs the three acceptance checks:
`POST /api/kb/search` with `strategy: "bm25"` for `does the k8 keyboard work on mac` (`scripts/payloads/kb_search_bm25_k8.json`; top-1 is a Mechanical Keyboard K8 section),
the model-number question `Can I take the Power Bank 20000mAh on a plane?` (`chat_model_number.json`; the answer carries `[n]`, the stream an `event: citations`, and the script then fetches the first cited chunk with `GET /api/kb/chunks/{id}`),
and `Do you offer gift wrapping?` (`chat_out_of_kb.json`; explicit refusal plus a ticket offer), followed by the newest `low_confidence_questions` row read with `docker compose exec mysql`. Captured output: `dev-notes/ch04-demo-output.txt`.

To reproduce an interrupted vectorize without hand-timing Ctrl+C, see `scripts/kb_interrupt_demo.py` (slows embedding and sends SIGINT in-process). In PowerShell, from the repo root:

```powershell
$env:KB_VECTORIZE_BATCH='2'; $env:PYTHONPATH='.'; uv run python scripts/kb_interrupt_demo.py 20 vectorize
```

It prints the raw SSE for the three acceptance phrases (uses `curl.exe`, not the PowerShell `curl` alias), then runs the extraction call:

```powershell
# 1) "Where is my order 1001?" -> event: tool query_logistics running/done, then the streamed answer
curl.exe -s -N -X POST http://127.0.0.1:8000/api/chat/stream -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_logistics.json"

# 2) "What is your return policy?" -> node=retrieve in the server log, answer with [n] citations (no tool event)
curl.exe -s -N -X POST http://127.0.0.1:8000/api/chat/stream -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_faq.json"

# 3) "How much is postage?" -> answered from the knowledge base (4.99 USD, free over 50 USD)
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
