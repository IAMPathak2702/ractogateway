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
        default=True,
        description=(
            "Accept any 'provider/model' string not listed in ``models``. Set False "
            "to expose only the aliases."
        ),
    )
    api_keys: list[str] = Field(
        default_factory=list,
        description="Bearer tokens clients must send. Empty = no authentication.",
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
        description="Per-client (API key or 'user' field) spend limit over a rolling day.",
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
