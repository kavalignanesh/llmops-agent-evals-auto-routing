"""FastAPI routes for the AI gateway."""

import logging
import os
import sqlite3
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from dotenv import load_dotenv

from .providers import InMemoryResponseCache, MockProvider, OpenAICompatibleProvider, RuleBasedRouter
from .schemas import ChatRequest, ChatResponse, UsageSummary
from .service import GatewayService, ProviderCallError
from .storage import SQLiteUsageStore

load_dotenv()
logger = logging.getLogger(__name__)


def _build_default_provider() -> InMemoryResponseCache:
    base_url = os.getenv("AI_GATEWAY_BASE_URL")
    api_key = os.getenv("AI_GATEWAY_API_KEY")
    if not api_key:
        if base_url:
            logger.warning("AI_GATEWAY_API_KEY is empty; using mock providers until a key is configured.")
        router = RuleBasedRouter(
            MockProvider("mock-cheap", input_cost_per_million=0.5, output_cost_per_million=1.0),
            MockProvider("mock-strong", input_cost_per_million=1.0, output_cost_per_million=2.0),
        )
        return _with_cache(router)
    if not base_url:
        raise ValueError("Set AI_GATEWAY_BASE_URL when AI_GATEWAY_API_KEY is configured.")

    def cost(variable: str) -> float:
        return float(os.getenv(variable, "0"))

    cheap = OpenAICompatibleProvider(
        base_url=base_url,
        api_key=api_key,
        model_name=os.getenv("AI_GATEWAY_CHEAP_MODEL") or "cheap-model",
        input_cost_per_million=cost("AI_GATEWAY_CHEAP_INPUT_COST_PER_MILLION_USD"),
        output_cost_per_million=cost("AI_GATEWAY_CHEAP_OUTPUT_COST_PER_MILLION_USD"),
    )
    strong = OpenAICompatibleProvider(
        base_url=base_url,
        api_key=api_key,
        model_name=os.getenv("AI_GATEWAY_STRONG_MODEL") or "strong-model",
        input_cost_per_million=cost("AI_GATEWAY_STRONG_INPUT_COST_PER_MILLION_USD"),
        output_cost_per_million=cost("AI_GATEWAY_STRONG_OUTPUT_COST_PER_MILLION_USD"),
    )
    return _with_cache(RuleBasedRouter(cheap, strong))


def _with_cache(router: RuleBasedRouter) -> InMemoryResponseCache:
    return InMemoryResponseCache(
        router,
        ttl_seconds=float(os.getenv("AI_GATEWAY_CACHE_TTL_SECONDS", "300")),
        max_entries=int(os.getenv("AI_GATEWAY_CACHE_MAX_ENTRIES", "512")),
    )


def create_app(service: GatewayService | None = None) -> FastAPI:
    if service is None:
        database_path = Path(os.getenv("GATEWAY_DB_PATH", "data/gateway.db"))
        service = GatewayService(_build_default_provider(), SQLiteUsageStore(database_path))

    app = FastAPI(
        title="Observable AI Gateway",
        description="A cached rule-based AI gateway with provider fallback and usage telemetry.",
        version="0.1.0",
    )
    app.state.gateway_service = service

    @app.exception_handler(ProviderCallError)
    async def handle_provider_error(_request: Request, error: ProviderCallError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(error)})

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "provider": service.provider.model_name}

    @app.get("/ready")
    async def readiness() -> dict[str, str]:
        try:
            service.usage_store.summary()
        except sqlite3.Error as error:
            raise HTTPException(status_code=503, detail="Usage storage is unavailable.") from error
        return {"status": "ready"}

    @app.get("/", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.post("/v1/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest) -> ChatResponse:
        messages = [message.model_dump() for message in payload.messages]
        return await service.chat(messages)

    @app.get("/v1/usage", response_model=UsageSummary)
    async def usage() -> UsageSummary:
        return service.usage_store.summary()

    return app


app = create_app()
