from langchain_core.runnables import RunnableLambda


def test_extract_returns_ticket_json(env):
    response = env.client.post("/api/extract", json={"text": "Order A1001 arrived broken."})
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "order_id": "A1001",
        "request_type": "return_refund",
        "expected_solution": "Return the item and get a refund.",
        "reason": "Damaged item",
        "missing_fields": [],
    }


def test_extract_failure_returns_502(make_env):
    def boom(_):
        raise RuntimeError("upstream down")

    env = make_env(extract_chain=RunnableLambda(boom))
    response = env.client.post("/api/extract", json={"text": "hello"})
    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Failed to extract after-sales details from the upstream model."
    )


def test_extract_failure_is_logged(make_env, caplog):
    def boom(_):
        raise RuntimeError("upstream down")

    env = make_env(extract_chain=RunnableLambda(boom))
    with caplog.at_level("ERROR", logger="app.api.routes.extract"):
        response = env.client.post("/api/extract", json={"text": "hello"})
    assert response.json()["detail"] == (
        "Failed to extract after-sales details from the upstream model."
    )
    assert any("RuntimeError" in r.getMessage() for r in caplog.records)


def test_extract_rejects_blank_text(env):
    assert env.client.post("/api/extract", json={"text": "  "}).status_code == 422
