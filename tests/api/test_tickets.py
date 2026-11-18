"""POST /api/conversations/{id}/tickets over a fake GraphRunner (spec 8.4)."""

from dataclasses import dataclass

import pytest
from sqlalchemy.exc import OperationalError

from app.api.deps import get_conversation_repository, get_graph_runner
from app.graph.runner import TicketOutcome
from app.tools.registry import TIMEOUT_MESSAGE, UNAVAILABLE_MESSAGE


@dataclass
class FakeTicketRunner:
    outcome: TicketOutcome
    calls: list | None = None

    async def create_ticket(self, conversation_id: int, user_id: str) -> TicketOutcome:
        (self.calls if self.calls is not None else []).append((conversation_id, user_id))
        return self.outcome


def _setup(env, outcome: TicketOutcome) -> FakeTicketRunner:
    runner = FakeTicketRunner(outcome, [])
    env.client.app.dependency_overrides[get_graph_runner] = lambda: runner
    return runner


def _conversation(env, user_id="u1") -> int:
    # A chat turn creates the conversation owned by user_id.
    from tests.api.test_chat import _post

    _post(env.client, user_id=user_id)
    return 1


def _ticket(env, conversation_id, user_id="u1"):
    return env.client.post(f"/api/conversations/{conversation_id}/tickets", json={"user_id": user_id})


def test_ticket_404_for_other_user(env):
    cid = _conversation(env, "u1")
    runner = _setup(env, TicketOutcome("created", "T1", "complaint"))
    response = _ticket(env, cid, user_id="someone-else")
    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found."}
    assert runner.calls == []


def test_ticket_404_for_unknown_conversation(env):
    _setup(env, TicketOutcome("created", "T1", "complaint"))
    assert _ticket(env, 99).status_code == 404


def test_ticket_409_without_option(env):
    cid = _conversation(env)
    _setup(env, TicketOutcome("no_option"))
    response = _ticket(env, cid)
    assert response.status_code == 409
    assert response.json() == {"detail": "No ticket option is available for this conversation."}


def test_ticket_200_shape(env):
    cid = _conversation(env)
    runner = _setup(env, TicketOutcome("created", "T20261117001", "complaint", existing=True))
    response = _ticket(env, cid)
    assert response.status_code == 200
    assert response.json() == {"ticket_no": "T20261117001", "ticket_type": "complaint", "existing": True}
    assert runner.calls == [(cid, "u1")]


@pytest.mark.parametrize("error", [UNAVAILABLE_MESSAGE, TIMEOUT_MESSAGE])
def test_ticket_503_for_transient_errors(env, error):
    cid = _conversation(env)
    _setup(env, TicketOutcome("failed", error=error))
    assert _ticket(env, cid).status_code == 503


def test_ticket_422_for_other_tool_errors(env):
    cid = _conversation(env)
    _setup(env, TicketOutcome("failed", error="Daily ticket limit reached. Please try again tomorrow."))
    response = _ticket(env, cid)
    assert response.status_code == 422
    assert response.json() == {"detail": "Daily ticket limit reached. Please try again tomorrow."}


def test_ticket_503_when_database_down_on_ownership_check(env):
    cid = _conversation(env)
    _setup(env, TicketOutcome("created", "T1", "complaint"))

    class DownRepo:
        async def get_owned(self, *_):
            raise OperationalError("select", {}, Exception("down"))

    env.client.app.dependency_overrides[get_conversation_repository] = lambda: DownRepo()
    assert _ticket(env, cid).status_code == 503


def test_ticket_422_for_blank_user_id(env):
    cid = _conversation(env)
    _setup(env, TicketOutcome("created", "T1", "complaint"))
    assert _ticket(env, cid, user_id="  ").status_code == 422
