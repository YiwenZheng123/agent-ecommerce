import pytest

from tests.api.conftest import parse_sse

ERROR_TEXT = "Upstream model request failed. Please try again later."


def _post(client, message="Hi", session_id="s1"):
    return client.post(
        "/api/chat/stream", json={"session_id": session_id, "message": message}
    )


def test_chat_streams_deltas_then_done(env):
    response = _post(env.client)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert parse_sse(response.text) == [
        (None, {"delta": "Hel"}),
        (None, {"delta": "lo"}),
        ("done", {"session_id": "s1"}),
    ]


def test_chat_second_turn_has_context(env):
    _post(env.client, message="My order is A1001")
    _post(env.client, message="Where is it?")
    second_input = " ".join(str(m.content) for m in env.model.seen_inputs[1])
    assert "My order is A1001" in second_input
    assert "Hello" in second_input


def test_chat_upstream_error_emits_error_event(make_env):
    env = make_env(chunks=["Hel", "lo"], fail_after=1)
    response = _post(env.client)
    events = parse_sse(response.text)
    assert events[-1] == ("error", {"error": ERROR_TEXT})
    assert all(event != "done" for event, _ in events)
    assert "upstream boom" not in response.text
    assert env.store.get("s1") == []


def test_chat_empty_reply_emits_error_event(make_env):
    env = make_env(chunks=["", ""])
    events = parse_sse(_post(env.client).text)
    assert events[-1] == ("error", {"error": ERROR_TEXT})
    assert all(event != "done" for event, _ in events)
    assert env.store.get("s1") == []


@pytest.mark.parametrize(
    "payload",
    [
        {"session_id": "s1", "message": "   "},
        {"session_id": "s1", "message": "x" * 4001},
        {"session_id": "", "message": "hi"},
        {"message": "hi"},
    ],
)
def test_chat_rejects_invalid_body(env, payload):
    response = env.client.post("/api/chat/stream", json=payload)
    assert response.status_code == 422
    assert env.model.seen_inputs == []


def test_chat_rejects_blank_message(env):
    response = _post(env.client, message="   \n ")
    assert response.status_code == 422
    assert env.model.seen_inputs == []


def test_chat_rejects_too_long_message(env):
    response = _post(env.client, message="x" * 4001)
    assert response.status_code == 422
    assert env.model.seen_inputs == []
