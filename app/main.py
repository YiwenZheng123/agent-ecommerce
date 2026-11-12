from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.deps import get_engine
from app.api.routes import chat, extract, health
from app.core.config import get_settings

WEB_DIR = Path(__file__).parent / "web"


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    if get_engine.cache_info().currsize:
        await get_engine().dispose()


def create_app() -> FastAPI:
    get_settings()  # fail fast at startup if configuration (e.g. LLM_API_KEY) is missing
    app = FastAPI(title="E-Commerce Customer Service API", lifespan=lifespan)
    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(extract.router)
    # Chat UI at "/". Mounted last so the API routes above take precedence.
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app()
