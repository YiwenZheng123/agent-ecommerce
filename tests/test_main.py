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
