"""Tracing: the Langfuse side channel is off without keys and never raises (spec ch09 section 1)."""

import logging
from contextlib import contextmanager

from app.core.config import Settings
from app.observability.langfuse import Tracing

METADATA = {"intent": "order", "route": "business", "gate": None}


def settings(**overrides) -> Settings:
    return Settings(llm_api_key="sk-test", _env_file=None, **overrides)


def test_tracing_disabled_is_noop(caplog, monkeypatch):
    # pymilvus runs load_dotenv() on import, so a local .env can leak LANGFUSE_* into os.environ.
    for name in ("LANGFUSE_ENABLED", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    for tracing in (
        Tracing.from_settings(settings()),
        # Enabled but without keys still counts as off.
        Tracing.from_settings(settings(langfuse_enabled=True)),
    ):
        assert tracing.enabled is False
        assert tracing.callbacks() == []
        with tracing.turn(1, "u1") as span:
            assert span.finish(METADATA, "order") is None
        tracing.score_feedback("abc", 0)
        tracing.shutdown()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


class FakeSpan:
    def __init__(self, fail: bool = False) -> None:
        self.trace_id = "0" * 31 + "1"
        self.fail = fail
        self.updates: list[dict] = []

    def update(self, **kwargs):
        if self.fail:
            raise RuntimeError("update")
        self.updates.append(kwargs)
        return self


class FakeClient:
    """Records calls; every method raises when `fail` is set."""

    def __init__(self, fail: bool = False, span: FakeSpan | None = None) -> None:
        self.fail = fail
        self.span = span or FakeSpan()
        self.observations: list[dict] = []
        self.scores: list[dict] = []
        self.shut = False

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        if self.fail:
            raise RuntimeError("down")
        self.observations.append(kwargs)
        yield self.span

    def create_score(self, **kwargs):
        if self.fail:
            raise RuntimeError("down")
        self.scores.append(kwargs)

    def shutdown(self):
        if self.fail:
            raise RuntimeError("down")
        self.shut = True


def test_tracing_records_turn_and_score():
    client = FakeClient()
    handler = object()
    tracing = Tracing(client, handler)
    assert tracing.enabled is True
    assert tracing.callbacks() == [handler]
    with tracing.turn(7, "u1") as span:
        assert span.finish(METADATA, "order") == client.span.trace_id
    assert client.observations[0]["name"] == "chat_turn"
    assert client.span.updates == [{"metadata": METADATA}]
    tracing.score_feedback("t1", 0)
    assert client.scores == [{"name": "user_feedback", "value": 0, "trace_id": "t1", "data_type": "NUMERIC"}]
    tracing.shutdown()
    assert client.shut


def test_tracing_swallows_client_errors(caplog):
    tracing = Tracing(FakeClient(fail=True), object())
    with caplog.at_level(logging.WARNING, logger="app.observability"):
        with tracing.turn(1, "u1") as span:
            assert span.finish(METADATA, "order") is None
        tracing.score_feedback("t1", 0)
        tracing.shutdown()
        # The span opens but writing its metadata fails: no trace id, still no exception.
        with Tracing(FakeClient(span=FakeSpan(fail=True)), object()).turn(1, "u1") as span:
            assert span.finish(METADATA, "order") is None
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 4
    assert all(r.getMessage().startswith("langfuse") for r in warnings)


def test_tracing_does_not_swallow_errors_of_the_turn():
    """turn() guards only Langfuse calls: an exception raised by the traced code still propagates."""
    tracing = Tracing(FakeClient(), object())
    try:
        with tracing.turn(1, "u1"):
            raise ValueError("graph failed")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_turn_propagates_the_chapter_tag(monkeypatch):
    """Spec 1: every turn trace carries tags=["ch09"]; the intent tag is added at finish."""
    import langfuse

    calls: list[dict] = []

    @contextmanager
    def fake_propagate(**kwargs):
        calls.append(kwargs)
        yield

    monkeypatch.setattr(langfuse, "propagate_attributes", fake_propagate)
    with Tracing(FakeClient(), object()).turn(7, "u1") as span:
        span.finish(METADATA, "order")
    assert calls[0]["tags"] == ["ch09"] and calls[0]["session_id"] == "7"
    assert calls[1] == {"tags": ["ch09", "intent:order"]}
