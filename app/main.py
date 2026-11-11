from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import chat, extract, health
from app.core.config import get_settings

WEB_DIR = Path(__file__).parent / "web"


def create_app() -> FastAPI:
    get_settings()  # fail fast at startup if configuration (e.g. LLM_API_KEY) is missing
    app = FastAPI(title="E-Commerce Customer Service API")
    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(extract.router)
    # Chat UI at "/". Mounted last so the API routes above take precedence.
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app()
