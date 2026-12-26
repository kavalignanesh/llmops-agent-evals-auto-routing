import sqlite3

import pytest
from fastapi.testclient import TestClient

from ai_gateway.api import create_app
from ai_gateway.providers import MockProvider
from ai_gateway.schemas import ChatRequest
from ai_gateway.service import GatewayService
from ai_gateway.storage import SQLiteUsageStore


@pytest.fixture
def client(tmp_path):
    store = SQLiteUsageStore(tmp_path / "usage.db")
    service = GatewayService(MockProvider(), store)
    with TestClient(create_app(service)) as test_client:
        yield test_client


def test_readiness_checks_usage_storage(client, monkeypatch):
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}

    def unavailable():
        raise sqlite3.OperationalError("database unavailable")

    monkeypatch.setattr(client.app.state.gateway_service.usage_store, "summary", unavailable)
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json() == {"detail": "Usage storage is unavailable."}


def test_chat_returns_a_mock_reply_and_records_usage(client):
    response = client.post(
        "/v1/chat",
        json={"messages": [{"role": "user", "content": "Hello gateway"}]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "mock-small"
    assert body["reply"] == "Mock response: Hello gateway"
    assert body["total_tokens"] == body["input_tokens"] + body["output_tokens"]
    assert body["estimated_cost_usd"] > 0

    usage = client.get("/v1/usage").json()
    assert usage["request_count"] == 1
    assert usage["success_count"] == 1
    assert usage["error_count"] == 0
    assert usage["total_tokens"] == body["total_tokens"]


def test_provider_errors_are_logged_without_storing_prompt_or_response(tmp_path):
    class BrokenProvider:
        model_name = "mock-broken"

        async def complete(self, messages):
            raise TimeoutError("provider timed out")

    store = SQLiteUsageStore(tmp_path / "errors.db")
    client = TestClient(create_app(GatewayService(BrokenProvider(), store)))
    response = client.post(
        "/v1/chat",
        json={"messages": [{"role": "user", "content": "keep this private"}]},
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "The model provider failed to complete the request."
    usage = client.get("/v1/usage").json()
    assert usage["request_count"] == 1
    assert usage["error_count"] == 1

    with sqlite3.connect(tmp_path / "errors.db") as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(request_logs)")}
        row = connection.execute(
            "SELECT status, error_type FROM request_logs"
        ).fetchone()
    assert "prompt" not in columns
    assert "response" not in columns
    assert row == ("error", "TimeoutError")


def test_chat_requires_at_least_one_valid_message(client):
    empty = client.post("/v1/chat", json={"messages": []})
    invalid_role = client.post(
        "/v1/chat", json={"messages": [{"role": "tool", "content": "Hi"}]}
    )

    assert empty.status_code == 422
    assert invalid_role.status_code == 422


def test_chat_request_schema_includes_valid_swagger_example():
    example = ChatRequest.model_json_schema()["example"]

    assert example == {
        "messages": [{"role": "user", "content": "Hello gateway"}]
    }


def test_local_dashboard_is_served(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "AI Gateway" in response.text
    assert "v1/chat" in response.text


def test_default_app_routes_and_caches_without_provider_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("GATEWAY_DB_PATH", str(tmp_path / "default.db"))
    monkeypatch.delenv("AI_GATEWAY_BASE_URL", raising=False)
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    payload = {"messages": [{"role": "user", "content": "Hello default gateway"}]}

    with TestClient(create_app()) as test_client:
        first = test_client.post("/v1/chat", json=payload).json()
        second = test_client.post("/v1/chat", json=payload).json()
        usage = test_client.get("/v1/usage").json()

    assert first["route"] == "cheap"
    assert first["model"] == "mock-cheap"
    assert second["cache_hit"] is True
    assert usage["cache_count"] == 1


def test_configured_provider_url_without_key_keeps_mock_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("GATEWAY_DB_PATH", str(tmp_path / "configured-without-key.db"))
    monkeypatch.setenv("AI_GATEWAY_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "")

    with TestClient(create_app()) as test_client:
        response = test_client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": "Hello"}]},
        )

    assert response.status_code == 200
    assert response.json()["model"] == "mock-cheap"
