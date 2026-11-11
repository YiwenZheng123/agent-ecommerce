# Developer shortcuts. Run from the repo root (.env is resolved relative to the working directory).
# Recipes are plain commands so they work whether make uses cmd.exe or sh.

PORT ?= 8000

.PHONY: help dev run test eval eval-extract eval-prompt demo

help:
	@echo make dev           - start the API + chat page with auto-reload on http://localhost:$(PORT)/
	@echo make run           - start the server without auto-reload
	@echo make test          - run the unit test suite
	@echo make eval          - run both eval sets against the real upstream (costs API calls)
	@echo make eval-extract  - run the extraction eval only
	@echo make eval-prompt   - run the prompt behavior eval only
	@echo make demo          - run the 3 acceptance curl calls (server must be running)

dev:
	uv run uvicorn app.main:app --reload --port $(PORT)

run:
	uv run uvicorn app.main:app --port $(PORT)

test:
	uv run pytest

eval: eval-extract eval-prompt

eval-extract:
	uv run python -m evals.run_extract_eval

eval-prompt:
	uv run python -m evals.run_prompt_eval

demo:
	powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo.ps1
