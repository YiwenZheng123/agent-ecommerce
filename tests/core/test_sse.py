from app.core.sse import delta_event, done_event, error_event


def test_delta_event():
    e = delta_event("Hello")
    assert e.event is None
    assert e.data == {"delta": "Hello"}


def test_done_event():
    e = done_event("sess-1")
    assert e.event == "done"
    assert e.data == {"session_id": "sess-1"}


def test_error_event():
    e = error_event("boom")
    assert e.event == "error"
    assert e.data == {"error": "boom"}
