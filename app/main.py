from fastapi import FastAPI

from app.api.routes import chat, extract, health
from app.core.config import get_settings


def create_app() -> FastAPI:
    get_settings()  # fail fast at startup if configuration (e.g. LLM_API_KEY) is missing
    app = FastAPI(title="E-Commerce Customer Service API")
    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(extract.router)
    return app


app = create_app()
