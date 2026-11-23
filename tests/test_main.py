import importlib
import logging
import logging.handlers

from app.core.config import get_settings


def test_create_app_gives_app_logger_one_info_handler(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("KB_PRELOAD", "false")
    get_settings.cache_clear()
    # Importing app.main runs the module-level create_app(), so a key must be set.
    create_app = importlib.import_module("app.main").create_app

    app_logger = logging.getLogger("app")
    saved_handlers, saved_level = app_logger.handlers[:], app_logger.level
    root = logging.getLogger()
    root_handlers, root_level = root.handlers[:], root.level
    app_logger.handlers.clear()
    app_logger.setLevel(logging.NOTSET)
    try:
        create_app()
        create_app()
        assert app_logger.level == logging.INFO
        assert len(app_logger.handlers) == 2  # stderr + log/app.log
        assert any(type(h) is logging.StreamHandler for h in app_logger.handlers)
        # The root logger is left alone.
        assert root.handlers == root_handlers
        assert root.level == root_level
    finally:
        app_logger.handlers[:] = saved_handlers
        app_logger.setLevel(saved_level)
        get_settings.cache_clear()


def test_app_log_file_written(tmp_path):
    from app.main import configure_app_logging

    app_logger = logging.getLogger("app")
    saved_handlers, saved_level = app_logger.handlers[:], app_logger.level
    app_logger.handlers.clear()
    try:
        log_dir = tmp_path / "nested" / "log"
        configure_app_logging(log_dir)
        configure_app_logging(log_dir)
        logging.getLogger("app.x").info("hi there")
        for h in app_logger.handlers:
            h.flush()
        assert "hi there" in (log_dir / "app.log").read_text(encoding="utf-8")
        file_handlers = [h for h in app_logger.handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
        assert len(file_handlers) == 1
        assert file_handlers[0].maxBytes == 10 * 1024 * 1024 and file_handlers[0].backupCount == 5
    finally:
        for h in app_logger.handlers:
            if h not in saved_handlers:
                h.close()
        app_logger.handlers[:] = saved_handlers
        app_logger.setLevel(saved_level)


def test_self_check_measures_exactly_the_agent_bound_tools(monkeypatch, tmp_path):
    """Spec 5.2: the measured size is the prompt plus the tools the agent binds (the refund set, the largest one):
    no query_faq, and offer_human_options / record_refund_verdict included."""
    import json

    from langchain_core.utils.function_calling import convert_to_openai_tool

    from app.core.config import Settings
    from app.graph.agent import offer_human_options, record_refund_verdict
    from app.memory import tokens
    from app.prompts.agent import build_agent_prompt
    from app.tools import build_registry

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("KB_PRELOAD", "false")
    get_settings.cache_clear()
    try:
        main = importlib.import_module("app.main")
        settings = Settings(llm_api_key="sk-test", _env_file=None)
        registry = build_registry(settings)
        assert "query_faq" in {t.name for t in registry.bind_schemas()}  # registered, but not bound to the agent
        monkeypatch.setattr(main, "get_registry", lambda: registry)
        bound = [registry.get(n) for n in ("query_order", "query_logistics", "query_product")]
        bound += [offer_human_options, record_refund_verdict]
        schemas = json.dumps([convert_to_openai_tool(t) for t in bound], ensure_ascii=False)
        expected = tokens.count_tokens([build_agent_prompt(settings.shop_name, settings.agent_name)])
        expected += tokens.count_text_tokens(schemas)
        assert main._measure_system_tokens(settings) == expected
    finally:
        get_settings.cache_clear()


def test_otel_exporter_failure_is_one_warning_in_app_log(tmp_path):
    """Langfuse down (ch09): one failed span export reaches app.log as exactly one WARNING, retry chatter dropped."""
    from app.main import configure_app_logging

    app_logger, otel_logger = logging.getLogger("app"), logging.getLogger("opentelemetry")
    sdk_logger = logging.getLogger("langfuse")
    saved = {lg: (lg.handlers[:], lg.level, lg.propagate) for lg in (app_logger, otel_logger, sdk_logger)}
    for lg in saved:
        lg.handlers.clear()
    try:
        log_dir = tmp_path / "log"
        configure_app_logging(log_dir)
        configure_app_logging(log_dir)
        exporter = logging.getLogger("opentelemetry.exporter.otlp.proto.http.trace_exporter")
        exporter.warning("Transient error %s encountered while exporting %s batch, retrying in %.2fs.", "refused", "span", 1.0)
        exporter.error("Failed to export %s batch due to timeout, max retries or shutdown.", "span")
        exporter.info("ignored")
        for h in otel_logger.handlers:
            h.flush()
        lines = (log_dir / "app.log").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        assert " WARNING opentelemetry.exporter.otlp.proto.http.trace_exporter: Failed to export span batch" in lines[0]
        # A failed score upload from the Langfuse SDK is downgraded the same way.
        logging.getLogger("langfuse").error("Unexpected error occurred.")
        for h in sdk_logger.handlers:
            h.flush()
        assert " WARNING langfuse: Unexpected error occurred." in (log_dir / "app.log").read_text(encoding="utf-8")
        # App records keep their level.
        logging.getLogger("app.x").error("boom")
        for h in app_logger.handlers:
            h.flush()
        assert " ERROR app.x: boom" in (log_dir / "app.log").read_text(encoding="utf-8")
    finally:
        for lg, (handlers, level, propagate) in saved.items():
            for h in lg.handlers:
                if h not in handlers:
                    h.close()
            lg.handlers[:] = handlers
            lg.setLevel(level)
            lg.propagate = propagate
