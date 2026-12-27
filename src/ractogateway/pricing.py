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

Unknown prices: one policy
--------------------------
A model missing from the table has no price.  The library handles that the
same way everywhere:

* **Reporting** (``LLMResponse.cost_usd``, :func:`cost_from_usage`, tracing
  and Prometheus metrics): the cost is *unknown* — ``None`` or omitted, never
  ``0.0``.
* **Enforcement** (:class:`~ractogateway.budget.SpendBudget`): one
  :class:`UnknownPricePolicy` decides what an unknown-price call costs, for the
  pre-call estimate, the settled charge and :meth:`~ractogateway.budget.SpendBudget.record`
  alike.  The default, ``"max_known"``, prices the call's tokens at the most
  expensive rates in the table (fail closed); ``"fixed"`` charges a flat amount
  per call; ``"reject"`` refuses the call.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from pydantic import BaseModel, Field

from ractogateway._model_caps import lookup_model
from ractogateway.exceptions import RactoGatewayError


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
        Model identifier (e.g. ``"gpt-4o"``).  Unknown models cost ``0.0``;
        budgets never use this value (see :func:`enforced_cost`).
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


def price_of(
    model: str | None, extra_table: Mapping[str, ModelPricing] | None = None
) -> ModelPricing | None:
    """The table entry for *model*, or ``None`` when its price is unknown."""
    if not model:
        return None
    return lookup_model(active_cost_table(extra_table), model)


# ---------------------------------------------------------------------------
# Unknown prices
# ---------------------------------------------------------------------------


class UnknownModelPriceError(RactoGatewayError):
    """The model has no pricing entry and the policy refuses such calls."""


UnknownPriceMode = Literal["max_known", "fixed", "reject"]


@dataclass(frozen=True)
class UnknownPricePolicy:
    """What a call to a model with no price costs (the one policy, see module docs).

    Parameters
    ----------
    mode:
        ``"max_known"`` (default): price the call's tokens at the highest input
        and output rates in the table — fail closed, but proportional to what
        the call actually used.  ``"fixed"``: charge ``fixed_usd`` per call.
        ``"reject"``: raise :class:`UnknownModelPriceError` before the call.
    fixed_usd:
        Flat per-call charge for ``mode="fixed"``.
    """

    mode: UnknownPriceMode = "max_known"
    fixed_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("max_known", "fixed", "reject"):
            raise ValueError(f"unknown price mode {self.mode!r}")
        if self.fixed_usd < 0:
            raise ValueError("fixed_usd must be >= 0.")

    @classmethod
    def coerce(cls, value: UnknownPricePolicy | UnknownPriceMode | None) -> UnknownPricePolicy:
        """Accept a policy, a mode string or ``None`` (the default policy)."""
        if value is None:
            return cls()
        if isinstance(value, UnknownPricePolicy):
            return value
        return cls(mode=value)

    def check_allowed(self, model: str | None) -> None:
        """Raise :class:`UnknownModelPriceError` when the policy refuses unknown prices."""
        if self.mode == "reject":
            raise UnknownModelPriceError(
                f"No price for model {model!r} and the unknown-price policy is 'reject'. "
                "Add it with price_table= / RACTOGATEWAY_PRICE_TABLE, or use another policy."
            )

    def charge(
        self,
        model: str | None,
        input_tokens: int,
        output_tokens: int,
        extra_table: Mapping[str, ModelPricing] | None = None,
    ) -> float:
        """USD charged for a call to an unpriced *model* that used these tokens."""
        self.check_allowed(model)
        if self.mode == "fixed":
            return self.fixed_usd
        table = active_cost_table(extra_table)
        in_rate = max(p.input_per_million for p in table.values())
        out_rate = max(p.output_per_million for p in table.values())
        return (max(input_tokens, 0) * in_rate + max(output_tokens, 0) * out_rate) / 1_000_000


#: Tokens assumed for a call that reported neither a cost nor any usage: a
#: prompt of 1,000 tokens and the default ``max_tokens`` of output.
ASSUMED_USAGE: Mapping[str, int] = MappingProxyType(
    {"prompt_tokens": 1_000, "completion_tokens": 4_096}
)


def usage_tokens(usage: Mapping[str, Any] | None) -> tuple[int, int] | None:
    """``(input, output)`` token counts from a normalised usage dict, ``None`` if absent."""
    if not usage:
        return None
    if "prompt_tokens" not in usage and "completion_tokens" not in usage:
        return None
    return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


def enforced_cost(
    model: str | None,
    usage: Mapping[str, Any] | None,
    policy: UnknownPricePolicy,
    extra_table: Mapping[str, ModelPricing] | None = None,
) -> float | None:
    """Cost a budget charges for one call, from its *actual* token usage.

    Known price: the table cost (with cache discounts).  Unknown price: the
    *policy* applied to the real tokens.  ``None`` when the usage carries no
    token counts (the caller falls back to its reservation).
    """
    tokens = usage_tokens(usage)
    if tokens is None:
        return None
    if model and usage:
        known = cost_from_usage(model, {k: int(v or 0) for k, v in usage.items()}, extra_table)
        if known is not None:
            return known
    return policy.charge(model, tokens[0], tokens[1], extra_table)


__all__ = [
    "ASSUMED_USAGE",
    "DEFAULT_COST_TABLE",
    "PRICE_TABLE_ENV",
    "PRICING_AS_OF",
    "STALE_AFTER_DAYS",
    "ModelPricing",
    "UnknownModelPriceError",
    "UnknownPriceMode",
    "UnknownPricePolicy",
    "active_cost_table",
    "compute_cost",
    "cost_from_usage",
    "enforced_cost",
    "load_price_table",
    "price_of",
    "pricing_age_days",
    "usage_tokens",
]
