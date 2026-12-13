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

Keeping prices current
----------------------
The built-in table was last checked on :data:`PRICING_AS_OF`.  A warning is
logged once when it is more than :data:`STALE_AFTER_DAYS` days old.  Override
or extend it without a release:

* per call site: ``extra_table=`` / ``price_table=``;
* process-wide: set ``RACTOGATEWAY_PRICE_TABLE=/path/prices.json`` (or
  ``.yaml``), a mapping ``{"model": {"input_per_million": 2.5,
  "output_per_million": 10.0}}``.  The file is re-read when it changes.

:func:`active_cost_table` returns the table actually in effect.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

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


logger = logging.getLogger(__name__)

#: Date the built-in prices were last checked against provider price pages.
PRICING_AS_OF: date = date(2026, 11, 30)
#: Age (days) after which a one-time staleness warning is logged.
STALE_AFTER_DAYS = 120
#: Environment variable naming a JSON / YAML file of price overrides.
PRICE_TABLE_ENV = "RACTOGATEWAY_PRICE_TABLE"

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


_override_lock = threading.Lock()
_override_cache: dict[str, Any] = {"path": None, "mtime": None, "table": {}}
_stale_warned = False


def load_price_table(path: str | Path) -> dict[str, ModelPricing]:
    """Read ``{model: {input_per_million, output_per_million, ...}}`` from JSON / YAML."""
    file = Path(path)
    text = file.read_text(encoding="utf-8")
    if file.suffix.lower() in {".yaml", ".yml"}:
        import importlib

        try:
            data: Any = importlib.import_module("yaml").safe_load(text)
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError("YAML price tables need PyYAML: pip install pyyaml") from exc
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{file}: price table must be a mapping of model -> prices")
    return {str(k): ModelPricing.model_validate(v) for k, v in data.items()}


def _env_overrides() -> dict[str, ModelPricing]:
    raw = os.environ.get(PRICE_TABLE_ENV)
    if not raw:
        return {}
    path = Path(raw)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        logger.warning("%s=%s: file not found; using built-in prices.", PRICE_TABLE_ENV, raw)
        return {}
    with _override_lock:
        if _override_cache["path"] == raw and _override_cache["mtime"] == mtime:
            cached: dict[str, ModelPricing] = _override_cache["table"]
            return cached
        try:
            table = load_price_table(path)
        except (ValueError, OSError) as exc:
            logger.warning(
                "%s=%s is invalid (%s); using built-in prices.", PRICE_TABLE_ENV, raw, exc
            )
            table = {}
        _override_cache.update(path=raw, mtime=mtime, table=table)
        return table


def pricing_age_days(today: date | None = None) -> int:
    """Days since the built-in table was last checked."""
    return ((today or date.today()) - PRICING_AS_OF).days


def _warn_if_stale() -> None:
    global _stale_warned  # noqa: PLW0603 - one-time warning flag
    if _stale_warned or os.environ.get(PRICE_TABLE_ENV):
        return
    _stale_warned = True
    age = pricing_age_days()
    if age > STALE_AFTER_DAYS:
        logger.warning(
            "ractogateway's built-in model prices are %d days old (as of %s); cost_usd and "
            "budgets may be inaccurate. Upgrade, or set %s to a JSON price file.",
            age,
            PRICING_AS_OF.isoformat(),
            PRICE_TABLE_ENV,
        )


def active_cost_table(
    extra_table: Mapping[str, ModelPricing] | None = None,
) -> dict[str, ModelPricing]:
    """Built-in prices, overridden by ``RACTOGATEWAY_PRICE_TABLE``, then *extra_table*."""
    _warn_if_stale()
    return {**DEFAULT_COST_TABLE, **_env_overrides(), **(extra_table or {})}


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
    table = active_cost_table(extra_table)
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
    table = active_cost_table(extra_table)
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


__all__ = [
    "DEFAULT_COST_TABLE",
    "PRICE_TABLE_ENV",
    "PRICING_AS_OF",
    "STALE_AFTER_DAYS",
    "ModelPricing",
    "active_cost_table",
    "compute_cost",
    "cost_from_usage",
    "load_price_table",
    "pricing_age_days",
]
