"""POST /api/conversations/{id}/refund-tickets over a real GraphRunner (spec 8.3)."""

import httpx
import pytest
from sqlalchemy import select

from app.api.deps import get_graph_runner
from app.db.models import Ticket
from tests.graph.test_runner import saver  # noqa: F401  (fixture)
from tests.graph.test_runner import message_rows, new_conversation, run, state_of
from tests.graph.test_runner_ticket import REFUND_MESSAGE, refund_ticket_runner

BODY = {"user_id": "u1", "reason": "defective"}


async def setup(make_env, seeded_session_factory, saver, *verdicts):
    runner = await refund_ticket_runner(seeded_session_factory, saver, *verdicts)
    env = make_env()
    env.client.app.dependency_overrides[get_graph_runner] = lambda: runner
    cid = await new_conversation(seeded_session_factory)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=env.client.app), base_url="http://test")
    return runner, client, cid


async def post(client, cid, body=None):
    return await client.post(f"/api/conversations/{cid}/refund-tickets", json=BODY if body is None else body)


async def tickets(session_factory) -> list[Ticket]:
    async with session_factory() as session:
        return list((await session.execute(select(Ticket).order_by(Ticket.ticket_no))).scalars().all())


async def test_refund_ticket_created_with_columns(make_env, seeded_session_factory, saver):
    runner, client, cid = await setup(make_env, seeded_session_factory, saver, "eligible")
    await run(runner, cid, REFUND_MESSAGE)
    response = await post(client, cid)
    assert response.status_code == 200
    body = response.json()
    assert body["existing"] is False and body["ticket_no"]
    (row,) = await tickets(seeded_session_factory)
    assert row.order_id == "1003" and row.refund_reason == "defective" and row.ticket_type == "售后"


async def test_refund_ticket_twice_is_409_then_existing_on_new_offer(make_env, seeded_session_factory, saver):
    runner, client, cid = await setup(make_env, seeded_session_factory, saver, "eligible", "eligible")
    await run(runner, cid, REFUND_MESSAGE)
    first = await post(client, cid)
    again = await post(client, cid)
    assert again.status_code == 409
    assert again.json() == {"detail": "No refund option is available for this conversation."}
    await run(runner, cid, REFUND_MESSAGE)
    second = await post(client, cid)
    assert second.status_code == 200
    assert second.json() == {"ticket_no": first.json()["ticket_no"], "existing": True}
    assert len(await tickets(seeded_session_factory)) == 1


@pytest.mark.parametrize("body", [{"user_id": "u1", "reason": "nope"}, {"user_id": "u1"}, {"user_id": "u1", "reason": "other", "note": "x" * 501}])
async def test_refund_ticket_invalid_body_422(make_env, seeded_session_factory, saver, body):
    runner, client, cid = await setup(make_env, seeded_session_factory, saver, "eligible")
    await run(runner, cid, REFUND_MESSAGE)
    assert (await post(client, cid, body)).status_code == 422
    assert await tickets(seeded_session_factory) == []


async def test_refund_ticket_without_offer_409(make_env, seeded_session_factory, saver):
    runner, client, cid = await setup(make_env, seeded_session_factory, saver, "not_eligible")
    await run(runner, cid, REFUND_MESSAGE)
    assert (await post(client, cid)).status_code == 409
    assert await tickets(seeded_session_factory) == []


async def test_refund_ticket_other_user_404(make_env, seeded_session_factory, saver):
    runner, client, cid = await setup(make_env, seeded_session_factory, saver, "eligible")
    await run(runner, cid, REFUND_MESSAGE)
    response = await post(client, cid, {"user_id": "someone-else", "reason": "defective"})
    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found."}
    assert (await post(client, 999)).status_code == 404
    assert await tickets(seeded_session_factory) == []


async def test_plain_ticket_not_swallowed_by_refund_ticket(make_env, seeded_session_factory, saver):
    runner, client, cid = await setup(make_env, seeded_session_factory, saver, "eligible", "not_eligible")
    await run(runner, cid, REFUND_MESSAGE)
    refund = (await post(client, cid)).json()
    await run(runner, cid, REFUND_MESSAGE)
    plain = await client.post(f"/api/conversations/{cid}/tickets", json={"user_id": "u1"})
    assert plain.status_code == 200
    assert plain.json()["existing"] is False and plain.json()["ticket_no"] != refund["ticket_no"]
    assert len(await tickets(seeded_session_factory)) == 2


async def test_refund_ticket_appends_history_message(make_env, seeded_session_factory, saver):
    runner, client, cid = await setup(make_env, seeded_session_factory, saver, "eligible")
    await run(runner, cid, REFUND_MESSAGE)
    ticket_no = (await post(client, cid, {**BODY, "note": "Cracked screen"})).json()["ticket_no"]
    expected = f"A refund ticket {ticket_no} has been submitted for order 1003."
    assert (await state_of(runner, cid))["messages"][-1].content == expected
    assert (await message_rows(seeded_session_factory))[-1] == ("assistant", expected)


async def test_refund_ticket_503_when_database_down(make_env, seeded_session_factory, saver, monkeypatch):
    from sqlalchemy.exc import OperationalError

    from app.repositories.tickets import TicketRepository

    async def down(*args, **kwargs):
        raise OperationalError("select", {}, Exception("down"))

    runner, client, cid = await setup(make_env, seeded_session_factory, saver, "eligible")
    await run(runner, cid, REFUND_MESSAGE)
    monkeypatch.setattr(TicketRepository, "find_pending_refund", down)
    assert (await post(client, cid)).status_code == 503
    assert (await state_of(runner, cid))["human_options"] == ["refund"]
