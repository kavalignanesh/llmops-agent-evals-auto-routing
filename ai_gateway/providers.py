"""Model provider adapters and the rule-based router."""

import asyncio
import hashlib
import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Protocol

import httpx2


@dataclass(frozen=True)
class Completion:
    model: str
    text: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    route: str = "direct"
    route_reason: str = "single-provider request"
    fallback_used: bool = False
    retry_count: int = 0
    cache_hit: bool = False


class ChatProvider(Protocol):
    model_name: str

    async def complete(self, messages: list[dict[str, str]]) -> Completion: ...


class MockProvider:
    """Return a predictable response without making an external API call."""

    def __init__(
        self,
        model_name: str = "mock-small",
        input_cost_per_million: float = 1.0,
        output_cost_per_million: float = 2.0,
    ) -> None:
        self.model_name = model_name
        self.input_cost_per_million = input_cost_per_million
        self.output_cost_per_million = output_cost_per_million

    async def complete(self, messages: list[dict[str, str]]) -> Completion:
        prompt = next(
            (message["content"] for message in reversed(messages) if message["role"] == "user"),
            messages[-1]["content"],
        )
        reply = f"Mock response: {prompt}"
        input_tokens = self._estimate_tokens(" ".join(message["content"] for message in messages))
        output_tokens = self._estimate_tokens(reply)
        estimated_cost = (
            input_tokens * self.input_cost_per_million
            + output_tokens * self.output_cost_per_million
        ) / 1_000_000
        return Completion(
            model=self.model_name,
            text=reply,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost,
        )

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        # Character-based estimate keeps the mock dependency-free; it is not a real tokenizer.
        return max(1, (len(text) + 3) // 4)


class OpenAICompatibleProvider:
    """Call a chat-completions endpoint that follows the OpenAI request format."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model_name: str,
        input_cost_per_million: float = 0.0,
        output_cost_per_million: float = 0.0,
        timeout_seconds: float = 30.0,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.api_key = api_key
        self.model_name = model_name
        self.input_cost_per_million = input_cost_per_million
        self.output_cost_per_million = output_cost_per_million
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    async def complete(self, messages: list[dict[str, str]]) -> Completion:
        async with httpx2.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout_seconds,
            transport=self.transport,
        ) as client:
            response = await client.post(
                "chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model_name, "messages": messages},
            )
        response.raise_for_status()
        payload = response.json()
        choices = payload.get("choices") or []
        if not choices or not choices[0].get("message", {}).get("content"):
            raise ValueError("Provider response did not include message content.")

        content = choices[0]["message"]["content"]
        usage = payload.get("usage") or {}
        prompt_text = " ".join(message["content"] for message in messages)
        estimated_input = MockProvider._estimate_tokens(prompt_text)
        estimated_output = MockProvider._estimate_tokens(content)
        input_tokens = int(usage.get("prompt_tokens", estimated_input))
        output_tokens = int(usage.get("completion_tokens", estimated_output))
        estimated_cost = (
            input_tokens * self.input_cost_per_million
            + output_tokens * self.output_cost_per_million
        ) / 1_000_000
        return Completion(
            model=self.model_name,
            text=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost,
        )


@dataclass(frozen=True)
class RouteDecision:
    tier: str
    reason: str
    provider: ChatProvider


class ProviderExhaustedError(RuntimeError):
    """Raised when both the selected provider and its fallback fail."""

    def __init__(
        self,
        *,
        route: str,
        route_reason: str,
        model_name: str,
        retry_count: int,
    ) -> None:
        super().__init__("The selected model and fallback provider both failed.")
        self.route = route
        self.route_reason = route_reason
        self.model_name = model_name
        self.retry_count = retry_count
        self.fallback_used = True


class RuleBasedRouter:
    """Choose a model tier from simple, visible prompt rules and retry on failure."""

    model_name = "rule-based-router"
    STRONG_KEYWORDS = ("analyze", "architecture", "compare", "debug", "design", "reason")
    CODE_MARKERS = ("```", "def ", "class ", "traceback", "stack trace", "exception")

    def __init__(
        self,
        cheap_provider: ChatProvider,
        strong_provider: ChatProvider,
        *,
        max_retries: int = 1,
        retry_backoff_seconds: float = 0.05,
        strong_prompt_length: int = 600,
    ) -> None:
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer.")
        if not math.isfinite(retry_backoff_seconds) or retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be finite and non-negative.")
        if isinstance(strong_prompt_length, bool) or not isinstance(strong_prompt_length, int) or strong_prompt_length < 1:
            raise ValueError("strong_prompt_length must be a positive integer.")
        self.cheap_provider = cheap_provider
        self.strong_provider = strong_provider
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.strong_prompt_length = strong_prompt_length

    def choose(self, messages: list[dict[str, str]]) -> RouteDecision:
        prompt = "\n".join(message["content"] for message in messages)
        normalized = prompt.lower()
        code_marker = next((marker for marker in self.CODE_MARKERS if marker in normalized), None)
        keyword = next((word for word in self.STRONG_KEYWORDS if word in normalized), None)

        if code_marker:
            return RouteDecision(
                "strong", f"Code or error marker: {code_marker}", self.strong_provider
            )
        if keyword:
            return RouteDecision(
                "strong", f"Complexity keyword: {keyword}", self.strong_provider
            )
        if len(prompt) >= self.strong_prompt_length:
            return RouteDecision(
                "strong",
                "Prompt exceeds the configured length threshold",
                self.strong_provider,
            )
        return RouteDecision("cheap", "No high-complexity rule matched", self.cheap_provider)

    async def complete(self, messages: list[dict[str, str]]) -> Completion:
        decision = self.choose(messages)
        retries = 0

        for attempt in range(self.max_retries + 1):
            try:
                completion = await decision.provider.complete(messages)
                return replace(
                    completion,
                    route=decision.tier,
                    route_reason=decision.reason,
                    fallback_used=False,
                    retry_count=retries,
                )
            except Exception:
                if attempt < self.max_retries:
                    retries += 1
                    await asyncio.sleep(self.retry_backoff_seconds * (2**attempt))

        fallback = self.strong_provider if decision.tier == "cheap" else self.cheap_provider
        try:
            completion = await fallback.complete(messages)
        except Exception as fallback_error:
            raise ProviderExhaustedError(
                route=decision.tier,
                route_reason=decision.reason,
                model_name=fallback.model_name,
                retry_count=retries,
            ) from fallback_error

        return replace(
            completion,
            route=decision.tier,
            route_reason=decision.reason,
            fallback_used=True,
            retry_count=retries,
        )


class InMemoryResponseCache:
    """Cache successful completions by the full message sequence for a short TTL."""

    model_name = "in-memory-response-cache"

    def __init__(
        self,
        provider: ChatProvider,
        *,
        ttl_seconds: float = 300.0,
        max_entries: int = 512,
    ) -> None:
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be finite and positive.")
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError("max_entries must be a positive integer.")
        self.provider = provider
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._entries: OrderedDict[str, tuple[float, Completion]] = OrderedDict()
        self._lock = asyncio.Lock()

    @staticmethod
    def _key(messages: list[dict[str, str]]) -> str:
        canonical = json.dumps(messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    async def complete(self, messages: list[dict[str, str]]) -> Completion:
        key = self._key(messages)
        now = time.monotonic()
        async with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                expires_at, completion = cached
                if expires_at > now:
                    self._entries.move_to_end(key)
                    return replace(
                        completion,
                        input_tokens=0,
                        output_tokens=0,
                        estimated_cost_usd=0.0,
                        fallback_used=False,
                        retry_count=0,
                        cache_hit=True,
                    )
                del self._entries[key]

        completion = await self.provider.complete(messages)
        async with self._lock:
            self._entries[key] = (time.monotonic() + self.ttl_seconds, completion)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
        return completion
