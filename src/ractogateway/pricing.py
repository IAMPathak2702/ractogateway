"""Model pricing — estimated USD cost for every LLM call.

Prices are USD per 1 million tokens, approximate, and may lag behind
provider announcements.  Extend or override them with ``extra_table=`` (or
``price_table=`` on the telemetry classes).

Every :class:`~ractogateway.adapters.base.LLMResponse` carries
``cost_usd`` computed from this table, including prompt-cache discounts:

* ``usage["cache_read_tokens"]`` are billed at :attr:`ModelPricing.cache_read_per_million`
* ``usage["cache_write_tokens"]`` at :attr:`ModelPricing.cache_write_per_million`

When a model has no explicit cache rates the provider's published
multipliers are used (Anthropic: read 0.1x, write 1.25x; Gemini: read 0.25x;
others: read 0.5x, write 1x).
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, Field

from ractogateway._model_caps import lookup_model


class ModelPricing(BaseModel):
    """USD cost per 1 million tokens for a specific model.

    Parameters
    ----------
    input_per_million:
        Price for 1 million uncached **input** (prompt) tokens.
    output_per_million:
        Price for 1 million **output** (completion) tokens.
    cache_read_per_million:
        Price for 1 million input tokens served from the provider's prompt
        cache.  ``None`` = derive from the provider's usual multiplier.
    cache_write_per_million:
        Price for 1 million input tokens written to the prompt cache.
        ``None`` = derive from the provider's usual multiplier.
    """

    input_per_million: float = Field(gt=0, description="USD per 1M input tokens.")
    output_per_million: float = Field(gt=0, description="USD per 1M output tokens.")
    cache_read_per_million: float | None = Field(
        default=None, ge=0, description="USD per 1M cache-read input tokens."
    )
    cache_write_per_million: float | None = Field(
        default=None, ge=0, description="USD per 1M cache-write input tokens."
    )


#: Default pricing table.  Keys are model identifiers as returned by the provider.
DEFAULT_COST_TABLE: dict[str, ModelPricing] = {
    # ── OpenAI ────────────────────────────────────────────────────────────────
    "gpt-5.5": ModelPricing(input_per_million=5.00, output_per_million=30.00),
    "gpt-5.4": ModelPricing(input_per_million=2.50, output_per_million=15.00),
    "gpt-4o": ModelPricing(input_per_million=2.50, output_per_million=10.00),
    "gpt-4o-mini": ModelPricing(input_per_million=0.15, output_per_million=0.60),
    "gpt-4-turbo": ModelPricing(input_per_million=10.00, output_per_million=30.00),
    "gpt-4": ModelPricing(input_per_million=30.00, output_per_million=60.00),
    "gpt-3.5-turbo": ModelPricing(input_per_million=0.50, output_per_million=1.50),
    "o1": ModelPricing(input_per_million=15.00, output_per_million=60.00),
    "o1-mini": ModelPricing(input_per_million=3.00, output_per_million=12.00),
    "o3-mini": ModelPricing(input_per_million=1.10, output_per_million=4.40),
    # ── Anthropic (first-party rates; Bedrock/Vertex bill separately) ────────
    "claude-fable-5-2": ModelPricing(input_per_million=8.00, output_per_million=40.00),
    "claude-fable-5-1": ModelPricing(input_per_million=10.00, output_per_million=50.00),
    "claude-fable-5": ModelPricing(input_per_million=10.00, output_per_million=50.00),
    "claude-opus-5-5": ModelPricing(input_per_million=4.00, output_per_million=20.00),
    "claude-opus-5": ModelPricing(input_per_million=5.00, output_per_million=25.00),
    "claude-opus-4-8": ModelPricing(input_per_million=5.00, output_per_million=25.00),
    "claude-opus-4-7": ModelPricing(input_per_million=5.00, output_per_million=25.00),
    "claude-opus-4-6": ModelPricing(input_per_million=5.00, output_per_million=25.00),
    "claude-sonnet-5-5": ModelPricing(input_per_million=2.00, output_per_million=10.00),
    "claude-sonnet-5": ModelPricing(input_per_million=2.00, output_per_million=10.00),
    "claude-sonnet-4-6": ModelPricing(input_per_million=3.00, output_per_million=15.00),
    "claude-haiku-5-5": ModelPricing(input_per_million=0.10, output_per_million=0.50),
    "claude-haiku-4-5": ModelPricing(input_per_million=1.00, output_per_million=5.00),
    "claude-haiku-4-5-20251001": ModelPricing(input_per_million=1.00, output_per_million=5.00),
    "claude-sonnet-4-5-20250929": ModelPricing(input_per_million=3.00, output_per_million=15.00),
    "claude-3-5-sonnet-20241022": ModelPricing(input_per_million=3.00, output_per_million=15.00),
    "claude-3-5-haiku-20241022": ModelPricing(input_per_million=0.80, output_per_million=4.00),
    "claude-3-opus-20240229": ModelPricing(input_per_million=15.00, output_per_million=75.00),
    "claude-3-haiku-20240307": ModelPricing(input_per_million=0.25, output_per_million=1.25),
    # ── Google Gemini ─────────────────────────────────────────────────────────
    "gemini-2.0-flash": ModelPricing(input_per_million=0.10, output_per_million=0.40),
    "gemini-2.0-flash-lite": ModelPricing(input_per_million=0.075, output_per_million=0.30),
    "gemini-2.5-pro": ModelPricing(input_per_million=1.25, output_per_million=10.00),
    "gemini-1.5-pro": ModelPricing(input_per_million=1.25, output_per_million=5.00),
    "gemini-1.5-flash": ModelPricing(input_per_million=0.075, output_per_million=0.30),
    "gemini-1.5-flash-8b": ModelPricing(input_per_million=0.0375, output_per_million=0.15),
    "gemini-1.0-pro": ModelPricing(input_per_million=0.50, output_per_million=1.50),
}


def _cache_multipliers(model: str) -> tuple[float, float]:
    """(read, write) multipliers of the input rate when no explicit cache price is set."""
    name = model.lower()
    if "claude" in name:
        return 0.1, 1.25
    if "gemini" in name:
        return 0.25, 1.0
    return 0.5, 1.0


def compute_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    extra_table: Mapping[str, ModelPricing] | None = None,
    *,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    """Compute the estimated USD cost for a single LLM call.

    Parameters
    ----------
    model:
        Model identifier (e.g. ``"gpt-4o"``).  Unknown models cost ``0.0``.
    input_tokens:
        Total prompt tokens, **including** any cache-read / cache-write tokens.
    output_tokens:
        Completion tokens produced.
    extra_table:
        ``{model: ModelPricing}`` entries that override or extend
        :data:`DEFAULT_COST_TABLE`.
    cache_read_tokens:
        Prompt tokens served from the provider's prompt cache.
    cache_write_tokens:
        Prompt tokens written to the provider's prompt cache.

    Returns
    -------
    float
        Estimated cost in USD, or ``0.0`` when the model is unknown.
    """
    table: dict[str, ModelPricing] = {**DEFAULT_COST_TABLE, **(extra_table or {})}
    pricing = lookup_model(table, model)
    if pricing is None:
        return 0.0
    read_mult, write_mult = _cache_multipliers(model)
    read_rate = (
        pricing.cache_read_per_million
        if pricing.cache_read_per_million is not None
        else pricing.input_per_million * read_mult
    )
    write_rate = (
        pricing.cache_write_per_million
        if pricing.cache_write_per_million is not None
        else pricing.input_per_million * write_mult
    )
    uncached = max(input_tokens - cache_read_tokens - cache_write_tokens, 0)
    return (
        uncached * pricing.input_per_million
        + cache_read_tokens * read_rate
        + cache_write_tokens * write_rate
        + output_tokens * pricing.output_per_million
    ) / 1_000_000


def cost_from_usage(
    model: str,
    usage: Mapping[str, int],
    extra_table: Mapping[str, ModelPricing] | None = None,
) -> float | None:
    """Cost of one response from its normalised ``usage`` dict.

    Returns ``None`` when the model is not in the pricing table or the
    usage carries no token counts, so "unknown" is never reported as ``0``.
    """
    if not usage:
        return None
    table: dict[str, ModelPricing] = {**DEFAULT_COST_TABLE, **(extra_table or {})}
    if lookup_model(table, model) is None:
        return None
    return compute_cost(
        model,
        int(usage.get("prompt_tokens", 0) or 0),
        int(usage.get("completion_tokens", 0) or 0),
        table,
        cache_read_tokens=int(usage.get("cache_read_tokens", 0) or 0),
        cache_write_tokens=int(usage.get("cache_write_tokens", 0) or 0),
    )


__all__ = ["DEFAULT_COST_TABLE", "ModelPricing", "compute_cost", "cost_from_usage"]
