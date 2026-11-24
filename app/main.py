import asyncio
import json
import logging
import logging.handlers
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.api.deps import (
    get_embedder,
    get_eval_scheduler,
    get_engine,
    get_flywheel,
    get_registry,
    get_reranker,
    get_summarizer,
    get_tracing,
    get_vector_store,
)
from app.api.routes import chat, conversations, extract, feedback, health, kb, review, tickets
from app.api.routes.health import warn_if_knowledge_empty
from app.core.config import get_settings
from app.graph.agent import bound_tools
from app.memory import tokens
from app.memory.budget import compute_budget, self_check
from app.prompts.agent import build_agent_prompt

WEB_DIR = Path(__file__).parent / "web"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


# Third-party loggers of the ch09 Langfuse side channel: the OTel span exporter and the Langfuse SDK (scores).
SIDE_CHANNEL_LOGGERS = ("opentelemetry", "langfuse")


class OtelExportFilter(logging.Filter):
    """Records of the side-channel loggers: observability never fails the app, so retry chatter is dropped and
    failures are downgraded to WARNING, leaving one WARNING per failed export. The exporter records name the
    endpoint, batch kind and exception only, the SDK's a generic message; never span contents."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not record.name.startswith(SIDE_CHANNEL_LOGGERS):
            return True
        if str(record.msg).startswith("Transient error"):
            return False
        if record.levelno > logging.WARNING:
            record.levelno, record.levelname = logging.WARNING, "WARNING"
        return True


def configure_app_logging(log_dir: Path = Path("log")) -> None:
    """Send app.* INFO lines to stderr and to <log_dir>/app.log (rotating); idempotent, root and uvicorn untouched.

    The ch09 side-channel loggers (OTel exporter, Langfuse SDK) share these handlers at WARNING through
    OtelExportFilter, instead of Python's last-resort stderr handler."""
    app_logger = logging.getLogger("app")
    app_logger.setLevel(logging.INFO)
    formatter = logging.Formatter(LOG_FORMAT)
    if not any(type(h) is logging.StreamHandler for h in app_logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        app_logger.addHandler(handler)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = str((log_dir / "app.log").resolve())
    if not any(
        isinstance(h, logging.handlers.RotatingFileHandler) and h.baseFilename == log_path
        for h in app_logger.handlers
    ):
        file_handler = logging.handlers.RotatingFileHandler(
            log_path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        app_logger.addHandler(file_handler)
    for handler in app_logger.handlers:
        if not any(isinstance(f, OtelExportFilter) for f in handler.filters):
            handler.addFilter(OtelExportFilter())
    for name in SIDE_CHANNEL_LOGGERS:
        side_logger = logging.getLogger(name)
        side_logger.setLevel(logging.WARNING)
        side_logger.propagate = False
        side_logger.handlers[:] = app_logger.handlers  # mirror, so repeated calls never stack duplicates


def _measure_system_tokens(settings) -> int | None:
    """Real system prompt + schema size of the tools the agent binds (refund set, the largest), for the self-check;
    None if it cannot be measured."""
    try:
        prompt = tokens.count_tokens([build_agent_prompt(settings.shop_name, settings.agent_name)])
        schemas = [convert_to_openai_tool(t) for t in bound_tools(get_registry(), refund=True)]
        return prompt + tokens.count_text_tokens(json.dumps(schemas, ensure_ascii=False))
    except Exception:
        logging.getLogger(__name__).warning("budget self-check: could not measure system prompt tokens", exc_info=True)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    tokens.configure(settings.token_chars_per_token)
    budget = compute_budget(settings)
    app.state.budget = budget
    self_check(budget, settings, _measure_system_tokens(settings))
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
    # Process-wide singletons built before any request: lru_cache deps resolved in the threadpool could otherwise be
    # built twice by concurrent first requests (two flywheel locks break serialized dedup). Cheap: no model loads.
    await asyncio.to_thread(get_tracing)
    get_flywheel()
    get_eval_scheduler()
    checkpoint_path = Path(settings.checkpoint_db_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    # The saver lives as long as the app; the graph runner is built over it on first use (get_graph_runner).
    async with AsyncSqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        app.state.checkpointer = saver
        yield
    if get_summarizer.cache_info().currsize:
        await get_summarizer().shutdown()
    if get_flywheel.cache_info().currsize and (flywheel := get_flywheel()) is not None:
        await flywheel.shutdown()
    if get_eval_scheduler.cache_info().currsize:
        await get_eval_scheduler().shutdown()
    if get_tracing.cache_info().currsize:
        # Flush pending spans and scores; blocking HTTP, so off the event loop.
        await asyncio.to_thread(get_tracing().shutdown)
    if check is not None and not check.done():
        check.cancel()
    if get_engine.cache_info().currsize:
        await get_engine().dispose()


def create_app() -> FastAPI:
    settings = get_settings()  # fail fast at startup if configuration (e.g. LLM_API_KEY) is missing
    configure_app_logging(Path(settings.log_dir))
    # No native HTTP server spans: once Langfuse installs the global tracer provider they would become the
    # never-exported parents of every turn's root span (ch09: the turn span is the trace root).
    app = FastAPI(title="E-Commerce Customer Service API", lifespan=lifespan, telemetry={"tracing": False})
    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(conversations.router)
    app.include_router(tickets.router)
    app.include_router(feedback.router)
    app.include_router(extract.router)
    app.include_router(kb.router)
    app.include_router(review.router)

    @app.get("/kb", include_in_schema=False)
    async def kb_page() -> FileResponse:
        return FileResponse(WEB_DIR / "kb.html", media_type="text/html")

    @app.get("/review", include_in_schema=False)
    async def review_page() -> FileResponse:
        return FileResponse(WEB_DIR / "review.html", media_type="text/html")

    # Chat UI at "/". Mounted last so the API routes above take precedence.
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app()
