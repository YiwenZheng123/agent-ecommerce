import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.api.deps import get_embedder, get_engine, get_reranker, get_vector_store
from app.api.routes import chat, extract, health, kb, tickets
from app.api.routes.health import warn_if_knowledge_empty
from app.core.config import get_settings
from app.memory import tokens

WEB_DIR = Path(__file__).parent / "web"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_app_logging() -> None:
    """Send app.* INFO lines (graph node / turn summaries) to stderr; idempotent, root and uvicorn untouched."""
    app_logger = logging.getLogger("app")
    app_logger.setLevel(logging.INFO)
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        app_logger.addHandler(handler)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    tokens.configure(settings.token_chars_per_token)
    if settings.kb_preload:
        # Load BGE-M3 and the reranker up front; a missing/broken model fails startup (fail fast).
        await asyncio.to_thread(get_embedder)
        await asyncio.to_thread(get_reranker)
        # Creating the store does not connect: a down Milvus never blocks startup.
        store = get_vector_store()
        # Warn about an empty knowledge base in the background, so a down Milvus never delays startup.
        check = asyncio.create_task(warn_if_knowledge_empty(store))
    else:
        check = None
    checkpoint_path = Path(settings.checkpoint_db_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    # The saver lives as long as the app; the graph runner is built over it on first use (get_graph_runner).
    async with AsyncSqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        app.state.checkpointer = saver
        yield
    if check is not None and not check.done():
        check.cancel()
    if get_engine.cache_info().currsize:
        await get_engine().dispose()


def create_app() -> FastAPI:
    get_settings()  # fail fast at startup if configuration (e.g. LLM_API_KEY) is missing
    configure_app_logging()
    app = FastAPI(title="E-Commerce Customer Service API", lifespan=lifespan)
    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(tickets.router)
    app.include_router(extract.router)
    app.include_router(kb.router)

    @app.get("/kb", include_in_schema=False)
    async def kb_page() -> FileResponse:
        return FileResponse(WEB_DIR / "kb.html", media_type="text/html")

    # Chat UI at "/". Mounted last so the API routes above take precedence.
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app()
