# Developer shortcuts. Run from the repo root (.env is resolved relative to the working directory).
# Recipes are plain commands so they work whether make uses cmd.exe or sh.

PORT ?= 8000

.PHONY: help dev run test test-mysql db-up db-reset kb-init-db kb-model eval eval-extract eval-prompt eval-tool eval-kb-mining demo

help:
	@echo make dev           - start the API + chat page with auto-reload on http://localhost:$(PORT)/
	@echo make run           - start the server without auto-reload
	@echo make test          - run the unit test suite
	@echo make test-mysql    - run the tests that need the Docker MySQL
	@echo make db-up         - start the Docker MySQL and Milvus and wait until they are healthy
	@echo make db-reset      - wipe the MySQL volume and start a fresh database
	@echo make kb-init-db    - create the ch03 knowledge tables on the running MySQL (skips existing ones)
	@echo make kb-model      - download the BGE-M3 model into F:/models/bge-m3
	@echo make eval          - run all eval sets against the real upstream (costs API calls)
	@echo make eval-extract  - run the extraction eval only
	@echo make eval-prompt   - run the prompt behavior eval only
	@echo make eval-tool     - run the tool-selection eval only
	@echo make eval-kb-mining - run the conversation-mining prompt eval (costs API calls)
	@echo make demo          - run the acceptance curl calls (server must be running)

dev:
	uv run uvicorn app.main:app --reload --port $(PORT)

run:
	uv run uvicorn app.main:app --port $(PORT)

test:
	uv run pytest

test-mysql:
	uv run pytest -m mysql

db-up:
	docker compose up -d --wait mysql milvus

db-reset:
	docker compose down -v
	docker compose up -d --wait mysql

eval: eval-tool eval-extract eval-prompt

eval-extract:
	uv run python -m evals.run_extract_eval

eval-prompt:
	uv run python -m evals.run_prompt_eval

eval-tool:
	uv run python -m evals.run_tool_eval

eval-kb-mining:
	uv run python -m evals.run_kb_mining_eval

demo:
	powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo.ps1

kb-init-db:
	uv run python scripts/kb_init_db.py

kb-model:
	uv run python scripts/download_model.py
