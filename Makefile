# Developer shortcuts. Run from the repo root (.env is resolved relative to the working directory).
# Recipes are plain commands so they work whether make uses cmd.exe or sh.

PORT ?= 8000

.PHONY: help dev run test demo-ch09 lf-up lf-down lf-tokens eval-flywheel flywheel-backfill eval-run eval-trend eval-rag eval-rag-cases eval-confidence test-mysql test-kb-real db-up db-reset db-migrate-ch06 db-migrate-ch07 db-migrate-ch09 ctx-reset kb-init-db kb-model kb-preview kb-build kb-vectorize kb-status kb-mine kb-rebuild eval eval-extract eval-prompt eval-tool eval-kb eval-kb-mining eval-rewrite eval-intent eval-resolve eval-summary eval-dialogue eval-expand eval-tokens eval-kb-dedup demo demo-ch06 demo-ch07

help:
	@echo make dev           - start the API + chat page with auto-reload on http://localhost:$(PORT)/
	@echo make run           - start the server without auto-reload
	@echo make test          - run the unit test suite
	@echo make test-mysql    - run the tests that need the Docker MySQL
	@echo make test-kb-real  - run the tests that need Docker MySQL, Milvus or the GPU (real knowledge-base backends)
	@echo make db-up         - start the Docker MySQL and Milvus and wait until they are healthy
	@echo make lf-up         - start the self-hosted Langfuse (docker-compose.langfuse.yml) on http://localhost:3100 and wait until it is up
	@echo make lf-down       - stop Langfuse (keeps its data volumes)
	@echo make lf-tokens     - token spend by intent read back from Langfuse (writes evals/reports/tokens-by-intent-*.md; ARGS="--days N")
	@echo make db-reset      - WIPES all MySQL and Milvus data, then starts fresh MySQL and Milvus
	@echo make db-migrate-ch06 - add order_id and refund_reason to tickets on the running MySQL (skips what exists)
	@echo make db-migrate-ch07 - add the ch07 context columns to conversations and create conversation_summaries on the running MySQL (skips what exists)
	@echo make db-migrate-ch09 - create review_queue and eval_runs and add the snapshot/match columns to low_confidence_questions on the running MySQL (run once)
	@echo make ctx-reset     - delete data/checkpoints.sqlite* (ch06 checkpoints are incompatible with ch07; run once before the demo)
	@echo make kb-init-db    - create the ch03/ch04 tables and add the product_category column on the running MySQL (skips what exists)
	@echo make kb-model      - download the BGE-M3 and bge-reranker-v2-m3 models into F:/models
	@echo make kb-preview    - list knowledge materials with chunk counts (dry run, no database)
	@echo make kb-build      - add new chunks from data/kb materials and manual entries as pending (only adds: edited or removed sources need kb-rebuild)
	@echo make kb-vectorize  - embed pending chunks into Milvus (GPU)
	@echo make kb-status     - show MySQL / Milvus reconciliation
	@echo make kb-mine       - seed history once, mine conversations, dedupe, promote, vectorize (costs API calls)
	@echo make kb-rebuild    - drop Milvus and knowledge_chunks and rebuild everything (keeps staging)
	@echo make eval          - run all eval sets against the real upstream (costs API calls)
	@echo make eval-extract  - run the extraction eval only
	@echo make eval-prompt   - run the prompt behavior eval only (query_faq is real: needs MySQL, Milvus, GPU)
	@echo make eval-tool     - run the tool-selection eval only
	@echo make eval-kb       - run the retrieval eval and KB_MIN_SCORE sweep (needs MySQL, Milvus, GPU)
	@echo make eval-kb-mining - run the conversation-mining prompt eval (costs API calls)
	@echo make eval-rewrite  - run the query-rewrite prompt eval (costs API calls)
	@echo make eval-flywheel - run the flywheel normalize+dedup prompt eval and write evals/reports/flywheel-*.md (costs API calls)
	@echo make eval-run      - run the full eval pipeline over the live knowledge segment (retrieval + generation) and write an eval_runs row (needs MySQL, Milvus, GPU; the generation segment costs API calls; ARGS=--retrieval-only makes no API calls: local vectors + reranker, no query rewrite)
	@echo make eval-trend    - print the eval_runs history with up/down marks against the previous run of the same kind (needs MySQL)
	@echo make flywheel-backfill - normalize + dedup every unmatched low-confidence question into review_queue (needs MySQL, GPU; costs API calls)
	@echo make eval-intent  - run the intent-classification eval and write evals/reports/intent-*.md (costs API calls)
	@echo make eval-resolve - run the coreference-resolution eval and write evals/reports/resolve-*.md (costs API calls)
	@echo make eval-summary - run the summary-prompt eval and write evals/reports/summary-*.md (costs API calls)
	@echo make eval-dialogue - run the multi-turn dialogue eval (resolver + classifier per turn) and write evals/reports/dialogue-*.md (costs API calls)
	@echo make eval-expand  - compare run vs run_many on refund / after-sales RAG cases and write evals/reports/expand-*.md (needs MySQL, Milvus, GPU; costs API calls)
	@echo make eval-tokens  - calibrate TOKEN_CHARS_PER_TOKEN against real upstream input_tokens and write evals/reports/tokens-*.md (needs MySQL; costs API calls)
	@echo make eval-rag      - run the four-strategy RAG eval and write evals/reports/rag-*.md + .json (needs MySQL, Milvus, GPU; costs API calls)
	@echo make eval-confidence - calibrate the evidence_confidence weights and threshold on the ch04 eval set and write evals/reports/confidence-*.md (needs MySQL, Milvus, GPU; costs rewrite API calls)
	@echo make eval-rag-cases - validate evals/rag_cases.jsonl labels against the KB (needs MySQL)
	@echo make eval-kb-dedup - run the KB_DEDUP_THRESHOLD probe on the mined seed rows (needs MySQL, GPU)
	@echo make demo          - run the acceptance curl calls (server must be running)
	@echo make demo-ch06     - run the ch06 end-to-end demo (server must be running; optional SERVER_LOG=path to show turn log lines)
	@echo make demo-ch07     - run the ch07 context-layers demo (starts its own servers on DEMO_PORT=8017; writes dev-notes/ch07-demo-output.txt; costs API calls)
	@echo make demo-ch09     - run the ch09 observability + flywheel demo (own server on DEMO_PORT=8017; writes dev-notes/ch09-demo-output.txt; writes to the dev DB; costs API calls)

dev:
	uv run uvicorn app.main:app --reload --port $(PORT)

run:
	uv run uvicorn app.main:app --port $(PORT)

test:
	uv run pytest

test-kb-real:
	uv run pytest -m "mysql or milvus or gpu"

test-mysql:
	uv run pytest -m mysql

db-up:
	docker compose up -d --wait mysql milvus

# Separate compose project "langfuse"; secrets and the LANGFUSE_INIT_* bootstrap come from .env.
lf-up:
	docker compose -f docker-compose.langfuse.yml up -d --wait

lf-down:
	docker compose -f docker-compose.langfuse.yml down

# Token spend by intent from Langfuse; widen the window with ARGS="--days 30".
lf-tokens:
	uv run python -m scripts.lf_token_by_intent $(ARGS)

db-reset:
	docker compose down -v
	docker compose up -d --wait mysql milvus

eval: eval-tool eval-extract eval-prompt

eval-extract:
	uv run python -m evals.run_extract_eval

eval-prompt:
	uv run python -m evals.run_prompt_eval

eval-tool:
	uv run python -m evals.run_tool_eval

eval-kb:
	uv run python -m evals.run_kb_eval

eval-kb-mining:
	uv run python -m evals.run_kb_mining_eval

eval-rag:
	uv run python -m evals.run_rag_eval

eval-confidence:
	uv run python -m evals.run_confidence_calibration

eval-rag-cases:
	uv run python -m evals.check_rag_cases

eval-kb-dedup:
	uv run python -m evals.run_kb_dedup_probe

eval-flywheel:
	uv run python -m evals.run_flywheel_eval

eval-run:
	uv run python -m evals.run_eval_pipeline $(ARGS)

eval-trend:
	uv run python -m evals.eval_trend

flywheel-backfill:
	uv run python -m app.flywheel.cli backfill

eval-rewrite:
	uv run python -m evals.run_rewrite_eval

eval-intent:
	uv run python -m evals.run_intent_eval

eval-resolve:
	uv run python -m evals.run_resolve_eval

eval-summary:
	uv run python -m evals.run_summary_eval

eval-dialogue:
	uv run python -m evals.run_dialogue_eval

eval-tokens:
	uv run python -m evals.run_token_calibration

eval-expand:
	uv run python -m evals.run_expand_eval

demo:
	powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo.ps1

db-migrate-ch06:
	docker compose exec -T mysql mysql --default-character-set=utf8mb4 -ucs -pcs customer_service < db/init/05_ch06_tickets.sql

db-migrate-ch07:
	docker compose exec -T mysql mysql --default-character-set=utf8mb4 -ucs -pcs customer_service < db/init/06_ch07_context.sql
	docker compose exec -T mysql mysql --default-character-set=utf8mb4 -ucs -pcs customer_service < db/init/07_ch07_layers.sql

db-migrate-ch09:
	docker compose exec -T mysql mysql --default-character-set=utf8mb4 -ucs -pcs customer_service < db/init/08_ch09_flywheel.sql

# python -c keeps this identical under cmd.exe, PowerShell and sh (no rm / del differences).
ctx-reset:
	uv run python -c "import glob, os; [os.remove(f) for f in glob.glob('data/checkpoints.sqlite*')]; print('checkpoints cleared')"

kb-init-db:
	uv run python scripts/kb_init_db.py

kb-model:
	uv run python scripts/download_model.py

kb-preview:
	uv run python -m app.knowledge.cli preview

kb-build:
	uv run python -m app.knowledge.cli build

kb-vectorize:
	uv run python -m app.knowledge.cli vectorize

kb-status:
	uv run python -m app.knowledge.cli status

kb-mine:
	uv run python -m app.knowledge.cli mine --seed

kb-rebuild:
	uv run python -m app.knowledge.cli rebuild --yes

demo-ch06:
	powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo_ch06.ps1 $(if $(SERVER_LOG),-ServerLog $(SERVER_LOG),)

# Starts and stops its own servers on DEMO_PORT (default 8017), so a dev server on 8000 can keep running.
demo-ch07:
	powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo_ch07.ps1 -Port $(or $(DEMO_PORT),8017) -OutFile dev-notes/ch07-demo-output.txt

# Starts and stops its own server on DEMO_PORT (default 8017). Writes to the dev DB (KB row, queue status, eval_runs).
demo-ch09:
	powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo_ch09.ps1 -Port $(or $(DEMO_PORT),8017) -OutFile dev-notes/ch09-demo-output.txt
