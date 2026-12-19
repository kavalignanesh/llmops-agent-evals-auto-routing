"""Coordinates provider calls and records request-level telemetry."""

from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from .providers import ChatProvider
from .schemas import ChatResponse
from .storage import SQLiteUsageStore


class ProviderCallError(Exception):
    """A model provider failed while handling a gateway request."""


class GatewayService:
    def __init__(self, provider: ChatProvider, usage_store: SQLiteUsageStore) -> None:
        self.provider = provider
        self.usage_store = usage_store

    async def chat(self, messages: list[dict[str, str]]) -> ChatResponse:
        request_id = str(uuid4())
        started = perf_counter()
        try:
            completion = await self.provider.complete(messages)
        except Exception as error:
            latency_ms = round((perf_counter() - started) * 1000, 3)
            route = getattr(error, "route", "direct")
            route_reason = getattr(error, "route_reason", "single-provider request")
            retry_count = getattr(error, "retry_count", 0)
            failed_model = getattr(error, "model_name", self.provider.model_name)
            self.usage_store.record(
                request_id=request_id,
                model=failed_model,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
                latency_ms=latency_ms,
                status="error",
                error_type=type(error).__name__,
                created_at=datetime.now(timezone.utc).isoformat(),
                route=route,
                route_reason=route_reason,
                fallback_used=bool(getattr(error, "fallback_used", False)),
                retry_count=retry_count,
            )
            raise ProviderCallError("The model provider failed to complete the request.") from error

        latency_ms = round((perf_counter() - started) * 1000, 3)
        self.usage_store.record(
            request_id=request_id,
            model=completion.model,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            estimated_cost_usd=completion.estimated_cost_usd,
            latency_ms=latency_ms,
            status="success",
            error_type=None,
            created_at=datetime.now(timezone.utc).isoformat(),
            route=completion.route,
            route_reason=completion.route_reason,
            fallback_used=completion.fallback_used,
            retry_count=completion.retry_count,
            cache_hit=completion.cache_hit,
        )
        return ChatResponse(
            request_id=request_id,
            model=completion.model,
            reply=completion.text,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            total_tokens=completion.input_tokens + completion.output_tokens,
            estimated_cost_usd=completion.estimated_cost_usd,
            latency_ms=latency_ms,
            route=completion.route,
            route_reason=completion.route_reason,
            fallback_used=completion.fallback_used,
            retry_count=completion.retry_count,
            cache_hit=completion.cache_hit,
        )
