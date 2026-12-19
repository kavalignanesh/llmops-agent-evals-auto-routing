import asyncio
import sqlite3

import httpx2
from fastapi.testclient import TestClient

from ai_gateway.api import create_app
from ai_gateway.providers import (
    Completion,
    InMemoryResponseCache,
    MockProvider,
    OpenAICompatibleProvider,
    RuleBasedRouter,
)
from ai_gateway.service import GatewayService
from ai_gateway.storage import SQLiteUsageStore


class FlakyProvider:
    def __init__(self, model_name, failures_before_success):
        self.model_name = model_name
        self.failures_before_success = failures_before_success
        self.calls = 0

    async def complete(self, messages):
        self.calls += 1
        if self.calls <= self.failures_before_success:
            raise TimeoutError("temporary provider timeout")
        return await MockProvider(self.model_name).complete(messages)


def build_client(tmp_path, cheap_provider, strong_provider, max_retries=1):
    router = RuleBasedRouter(
        cheap_provider,
        strong_provider,
        max_retries=max_retries,
        retry_backoff_seconds=0,
    )
    service = GatewayService(router, SQLiteUsageStore(tmp_path / "routing.db"))
    return TestClient(create_app(service))


def test_router_selects_cheap_and_strong_tiers(tmp_path):
    cheap = MockProvider("mock-cheap")
    strong = MockProvider("mock-strong")
    client = build_client(tmp_path, cheap, strong)

    easy = client.post(
        "/v1/chat", json={"messages": [{"role": "user", "content": "Hello"}]}
    ).json()
    hard = client.post(
        "/v1/chat", json={"messages": [{"role": "user", "content": "Debug this code"}]}
    ).json()

    assert easy["route"] == "cheap"
    assert easy["model"] == "mock-cheap"
    assert easy["route_reason"] == "No high-complexity rule matched"
    assert hard["route"] == "strong"
    assert hard["model"] == "mock-strong"
    assert "debug" in hard["route_reason"]


def test_router_retries_then_falls_back_and_records_both(tmp_path):
    cheap = FlakyProvider("mock-cheap", failures_before_success=10)
    strong = MockProvider("mock-strong")
    client = build_client(tmp_path, cheap, strong)

    response = client.post(
        "/v1/chat", json={"messages": [{"role": "user", "content": "Hello"}]}
    )

    assert response.status_code == 200
    body = response.json()
    assert cheap.calls == 2
    assert body["route"] == "cheap"
    assert body["model"] == "mock-strong"
    assert body["fallback_used"] is True
    assert body["retry_count"] == 1

    usage = client.get("/v1/usage").json()
    assert usage["fallback_count"] == 1
    assert usage["retry_count"] == 1
    with sqlite3.connect(tmp_path / "routing.db") as connection:
        row = connection.execute(
            "SELECT model, route, fallback_used, retry_count FROM request_logs"
        ).fetchone()
    assert row == ("mock-strong", "cheap", 1, 1)


def test_router_returns_502_when_primary_and_fallback_fail(tmp_path):
    cheap = FlakyProvider("mock-cheap", failures_before_success=10)
    strong = FlakyProvider("mock-strong", failures_before_success=10)
    client = build_client(tmp_path, cheap, strong)

    response = client.post(
        "/v1/chat", json={"messages": [{"role": "user", "content": "Hello"}]}
    )

    assert response.status_code == 502
    usage = client.get("/v1/usage").json()
    assert usage["request_count"] == 1
    assert usage["error_count"] == 1
    assert usage["fallback_count"] == 1
    assert usage["retry_count"] == 1


def test_openai_compatible_provider_maps_usage_without_network():
    async def handler(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx2.Response(
            200,
            json={
                "choices": [{"message": {"content": "Provider reply"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            },
        )

    provider = OpenAICompatibleProvider(
        base_url="https://provider.test/v1",
        api_key="test-key",
        model_name="example-model",
        input_cost_per_million=1.0,
        output_cost_per_million=2.0,
        transport=httpx2.MockTransport(handler),
    )
    result = asyncio.run(
        provider.complete([{"role": "user", "content": "Hello"}])
    )

    assert result == Completion(
        model="example-model",
        text="Provider reply",
        input_tokens=7,
        output_tokens=3,
        estimated_cost_usd=0.000013,
    )


def test_cache_returns_repeat_reply_without_charging_new_tokens(tmp_path):
    class CountingProvider(MockProvider):
        def __init__(self, model_name):
            super().__init__(model_name)
            self.calls = 0

        async def complete(self, messages):
            self.calls += 1
            return await super().complete(messages)

    cheap = CountingProvider("mock-cheap")
    strong = CountingProvider("mock-strong")
    router = RuleBasedRouter(cheap, strong)
    cache = InMemoryResponseCache(router, ttl_seconds=60, max_entries=8)
    service = GatewayService(cache, SQLiteUsageStore(tmp_path / "cache.db"))
    client = TestClient(create_app(service))
    payload = {"messages": [{"role": "user", "content": "Hello cache"}]}

    first = client.post("/v1/chat", json=payload).json()
    second = client.post("/v1/chat", json=payload).json()

    assert cheap.calls == 1
    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert second["reply"] == first["reply"]
    assert second["total_tokens"] == 0
    assert second["estimated_cost_usd"] == 0
    usage = client.get("/v1/usage").json()
    assert usage["request_count"] == 2
    assert usage["cache_count"] == 1
    assert usage["total_tokens"] == first["total_tokens"]
