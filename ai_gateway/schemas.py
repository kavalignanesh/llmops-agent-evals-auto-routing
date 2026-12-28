"""HTTP request and response models for the gateway."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def reject_blank_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message content must not be blank.")
        return value


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "messages": [{"role": "user", "content": "Hello gateway"}]
            }
        }
    )

    messages: list[ChatMessage] = Field(min_length=1)


class ChatResponse(BaseModel):
    request_id: str
    model: str
    reply: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    route: str
    route_reason: str
    fallback_used: bool
    retry_count: int
    cache_hit: bool


class UsageSummary(BaseModel):
    request_count: int
    success_count: int
    error_count: int
    total_tokens: int
    estimated_cost_usd: float
    average_latency_ms: float
    fallback_count: int
    retry_count: int
    cache_count: int
