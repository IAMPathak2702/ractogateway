"""Configuration for the OpenAI-compatible gateway server."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ractogateway.resilience import RetryPolicy


class GatewayServerConfig(BaseModel):
    """Settings for :func:`~ractogateway.server.create_app`.

    Load from a JSON (or YAML, when PyYAML is installed) file with
    :meth:`from_file`.  Example ``gateway.json``::

        {
          "models": {
            "smart": ["anthropic/claude-sonnet-5-5", "openai/gpt-5.5"],
            "fast": "groq/llama-3.3-70b-versatile"
          },
          "allow_any_model": false,
          "api_keys": ["sk-team-123"],
          "retry_attempts": 3,
          "pii_redaction": true,
          "block_prompt_injection": true,
          "budget_usd_per_day": 20.0
        }
    """

    models: dict[str, str | list[str]] = Field(
        default_factory=dict,
        description=(
            "Model aliases clients may request. A string is one model; a list is a "
            "fallback chain tried in order."
        ),
    )
    allow_any_model: bool = Field(
        default=False,
        description=(
            "Accept any 'provider/model' string not listed in ``models``. Off by "
            "default: clients can only use the configured aliases, so they cannot "
            "spend your keys on arbitrary (possibly expensive) models."
        ),
    )
    api_keys: list[str] = Field(
        default_factory=list,
        description=(
            "Bearer tokens clients must send. Empty = no authentication, which "
            ":func:`~ractogateway.server.serve` only allows on a loopback address. "
            "When keys are set, the caller's identity (for budgets) is derived from "
            "the key, never from the request body."
        ),
    )
    max_body_bytes: int = Field(
        default=1_000_000, gt=0, description="Reject request bodies larger than this (413)."
    )
    request_timeout_s: float | None = Field(
        default=300.0,
        gt=0,
        description="Deadline for one non-streaming request; exceeded -> 504.",
    )
    max_requests_per_minute: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Per-client request limit (in-process, fixed one-minute window). "
            "Use a reverse proxy or RedisRateLimiter for fleet-wide limits."
        ),
    )
    retry_attempts: int = Field(default=2, ge=1, le=10, description="Attempts per provider.")
    prompt_caching: bool = Field(
        default=False, description="Turn on provider prompt caching for every request."
    )
    pii_redaction: bool = Field(default=False, description="Redact PII from inputs.")
    block_prompt_injection: bool = Field(
        default=False, description="Reject inputs that look like prompt injection."
    )
    max_input_chars: int | None = Field(
        default=None, gt=0, description="Reject user messages longer than this."
    )
    budget_usd_per_day: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Per-client spend limit over a rolling day. The client is the API key "
            "when keys are configured, else the body's 'user' field."
        ),
    )
    kit_options: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra constructor arguments passed to every kit (e.g. timeouts).",
    )

    @property
    def retry(self) -> RetryPolicy | None:
        """The retry policy implied by ``retry_attempts``."""
        return RetryPolicy(max_attempts=self.retry_attempts) if self.retry_attempts > 1 else None

    @classmethod
    def from_file(cls, path: str | Path) -> GatewayServerConfig:
        """Read settings from a ``.json`` or ``.yaml`` / ``.yml`` file."""
        file = Path(path)
        text = file.read_text(encoding="utf-8")
        data: Any
        if file.suffix.lower() in {".yaml", ".yml"}:
            try:
                yaml = importlib.import_module("yaml")
            except ImportError as exc:  # pragma: no cover - depends on env
                raise ImportError(
                    "YAML config needs PyYAML: pip install pyyaml (or use JSON)."
                ) from exc
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        return cls.model_validate(data or {})
