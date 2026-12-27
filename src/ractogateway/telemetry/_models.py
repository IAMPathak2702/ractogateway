"""Telemetry data models — shared across tracer, metrics, and pricing."""

from __future__ import annotations

import time
from collections.abc import Mapping

from pydantic import BaseModel, Field

from ractogateway._model_caps import lookup_model
from ractogateway.pricing import ModelPricing

__all__ = ["ModelPricing", "SpanRecord", "call_cost"]


class SpanRecord(BaseModel):
    """In-memory span record — captured when ``RactoTracer(in_memory=True)``.

    Useful for unit tests: inspect ``.spans`` after a call and assert on
    attributes without requiring an external OTEL backend.

    Parameters
    ----------
    name:
        OTEL span name (``"llm.chat"`` or ``"llm.embed"``).
    provider:
        Provider string — ``"openai"``, ``"google"``, or ``"anthropic"``.
    model:
        Model identifier as passed to the kit (e.g. ``"gpt-4o"``).
    operation:
        Operation type — ``"chat"``, ``"stream"``, or ``"embed"``.
    latency_ms:
        Total wall-clock latency of the LLM call in milliseconds.
    input_tokens:
        Number of prompt / input tokens consumed.
    output_tokens:
        Number of completion / output tokens produced.
    cost_usd:
        Estimated cost in USD derived from the pricing table; ``None`` when the
        model has no price (unknown is never reported as ``0``).
    cache_hit:
        Which cache served the result: ``"exact"``, ``"semantic"``,
        or ``"miss"`` when the LLM API was actually called.
    tool_calls:
        Number of tool calls present in the response.
    status:
        ``"ok"`` on success, ``"error"`` on exception.
    error_type:
        Exception class name when ``status == "error"``, else ``None``.
    timestamp:
        Unix timestamp (``time.time()``) when the span was recorded.
    """

    name: str
    provider: str
    model: str
    operation: str
    latency_ms: float = Field(ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    cache_hit: str = Field(default="miss")
    tool_calls: int = Field(default=0, ge=0)
    status: str = Field(default="ok")
    error_type: str | None = Field(default=None)
    timestamp: float = Field(default_factory=time.time)


def call_cost(
    table: Mapping[str, ModelPricing], model: str, input_tokens: int, output_tokens: int
) -> float | None:
    """Cost of a call, ``None`` when the model has no price (never reported as 0)."""
    pricing = lookup_model(table, model)
    if pricing is None:
        return None
    return (
        input_tokens * pricing.input_per_million + output_tokens * pricing.output_per_million
    ) / 1_000_000
