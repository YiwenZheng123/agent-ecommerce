import importlib
import logging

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
        assert len(app_logger.handlers) == 1
        assert isinstance(app_logger.handlers[0], logging.StreamHandler)
        # The root logger is left alone.
        assert root.handlers == root_handlers
        assert root.level == root_level
    finally:
        app_logger.handlers[:] = saved_handlers
        app_logger.setLevel(saved_level)
        get_settings.cache_clear()
