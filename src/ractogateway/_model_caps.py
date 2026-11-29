"""Model-capability detection shared by the provider adapters.

Newer reasoning models reject request parameters that older models require
(e.g. ``temperature`` on Claude Opus 5.5 / OpenAI GPT-5, ``budget_tokens`` on
current Claude models, ``max_tokens`` on OpenAI reasoning models).  Rather
than hard-coding every model ID, the helpers here parse the model family and
version from the identifier so new releases in a known family keep working.

Every helper accepts provider-decorated IDs too: Bedrock inference profiles
(``us.anthropic.claude-...-v1:0``), ARNs, and Vertex ``@date`` suffixes.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypeVar

_V = TypeVar("_V")

ReasoningEffort = Literal["minimal", "low", "medium", "high", "xhigh", "max"]

#: Effort values accepted by ``ChatConfig.reasoning_effort``.
REASONING_EFFORTS: tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh", "max")


# ---------------------------------------------------------------------------
# Anthropic Claude
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnthropicCaps:
    """What a Claude model accepts on the Messages / Converse API."""

    #: ``thinking={"type": "adaptive"}`` is the way to turn thinking on.
    adaptive_thinking: bool
    #: ``thinking={"type": "enabled", "budget_tokens": N}`` is accepted.
    budget_thinking: bool
    #: ``temperature`` / ``top_p`` / ``top_k`` are accepted.
    sampling_params: bool
    #: ``output_config={"effort": ...}`` is accepted.
    effort: bool
    #: ``xhigh`` / ``max`` effort levels exist.
    extended_effort: bool
    #: Thinking text is hidden unless ``display="summarized"`` is sent.
    thinking_display_param: bool


_CLAUDE_NEW_RE = re.compile(r"claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d{1,2}))?(?!\d)")
_CLAUDE_OLD_RE = re.compile(r"claude-(\d+)(?:-(\d))?-(opus|sonnet|haiku)")

_LEGACY_CAPS = AnthropicCaps(
    adaptive_thinking=False,
    budget_thinking=True,
    sampling_params=True,
    effort=False,
    extended_effort=False,
    thinking_display_param=False,
)


def _strip_provider_decorations(model: str) -> str:
    """``arn:...:inference-profile/us.anthropic.claude-x-v1:0`` → ``claude-x``."""
    name = model.strip().lower()
    name = name.rsplit("/", 1)[-1]  # ARN / path
    name = name.split("@", 1)[0]  # Vertex snapshot suffix
    name = re.sub(r"-v\d+(:\d+)?$", "", name)  # Bedrock version suffix
    return name


def parse_claude_version(model: str) -> tuple[str, float] | None:
    """Return ``(family, version)`` for a Claude model id, or ``None``.

    >>> parse_claude_version("us.anthropic.claude-sonnet-4-5-20250929-v1:0")
    ('sonnet', 4.5)
    >>> parse_claude_version("claude-opus-5-5")
    ('opus', 5.5)
    >>> parse_claude_version("claude-3-5-haiku-20241022")
    ('haiku', 3.5)
    """
    name = _strip_provider_decorations(model)
    m = _CLAUDE_NEW_RE.search(name)
    if m:
        major = int(m.group(2))
        # A trailing 8-digit date is not a minor version (handled by the regex
        # limiting the minor group to 1-2 digits).
        minor = int(m.group(3)) if m.group(3) else 0
        return m.group(1), major + minor / 10
    m = _CLAUDE_OLD_RE.search(name)
    if m:
        major = int(m.group(1))
        minor = int(m.group(2)) if m.group(2) else 0
        return m.group(3), major + minor / 10
    return None


def anthropic_caps(model: str) -> AnthropicCaps:
    """Capabilities of a Claude model; unknown IDs get the legacy (permissive) caps."""
    parsed = parse_claude_version(model)
    if parsed is None:
        return _LEGACY_CAPS
    family, version = parsed

    if family in ("fable", "mythos") or version >= 4.7:  # noqa: PLR2004
        # Opus 4.7+/5.x, Sonnet 5.x, Haiku 5.x, Fable/Mythos: adaptive only,
        # sampling params and budget_tokens return 400.
        return AnthropicCaps(
            adaptive_thinking=True,
            budget_thinking=False,
            sampling_params=False,
            effort=True,
            extended_effort=True,
            thinking_display_param=True,
        )
    if version >= 4.6:  # noqa: PLR2004
        # Opus 4.6 / Sonnet 4.6: adaptive recommended, budget deprecated.
        return AnthropicCaps(
            adaptive_thinking=True,
            budget_thinking=False,
            sampling_params=True,
            effort=True,
            extended_effort=False,
            thinking_display_param=False,
        )
    if family == "opus" and version >= 4.5:  # noqa: PLR2004
        return AnthropicCaps(
            adaptive_thinking=False,
            budget_thinking=True,
            sampling_params=True,
            effort=True,
            extended_effort=False,
            thinking_display_param=False,
        )
    return _LEGACY_CAPS


def anthropic_effort(caps: AnthropicCaps, effort: str | None) -> str | None:
    """Map a generic effort level onto what this Claude model accepts."""
    if effort is None or not caps.effort:
        return None
    if effort == "minimal":
        return "low"
    if effort == "xhigh" and not caps.extended_effort:
        return "high"
    if effort == "max" and not caps.adaptive_thinking:
        return "high"  # Opus 4.5 accepts only low/medium/high
    return effort


def anthropic_thinking_param(
    caps: AnthropicCaps,
    *,
    native_thinking: bool,
    thinking_budget: int,
    max_tokens: int,
) -> dict[str, object] | None:
    """Build the ``thinking`` request field (``None`` → omit it)."""
    if not native_thinking:
        return None
    if caps.adaptive_thinking:
        param: dict[str, object] = {"type": "adaptive"}
        if caps.thinking_display_param:
            # Newer models hide thinking text by default; the caller asked to see it.
            param["display"] = "summarized"
        return param
    # budget_tokens must be >= 1024 and < max_tokens.
    budget = max(1024, thinking_budget)
    if budget >= max_tokens:
        budget = max(1024, max_tokens - 1)
    return {"type": "enabled", "budget_tokens": budget}


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------

_OPENAI_REASONING_RE = re.compile(r"^(?:o\d+|gpt-(?:[5-9]|\d{2,}))(?:[.\-]|$)")


def is_openai_reasoning_model(model: str) -> bool:
    """True for o-series and GPT-5+ models (no ``temperature``, ``max_completion_tokens``).

    ``*-chat*`` variants (e.g. ``gpt-5-chat-latest``) are non-reasoning.
    """
    name = model.strip().lower().rsplit("/", 1)[-1]
    if "-chat" in name:
        return False
    return bool(_OPENAI_REASONING_RE.match(name))


def openai_effort(effort: str | None) -> str | None:
    if effort is None:
        return None
    return "xhigh" if effort == "max" else effort


# ---------------------------------------------------------------------------
# Google Gemini
# ---------------------------------------------------------------------------

_GEMINI_RE = re.compile(r"gemini-(\d+)(?:\.(\d+))?")


def gemini_uses_thinking_level(model: str) -> bool:
    """Gemini 3+ uses ``thinking_level``; 2.x uses ``thinking_budget``.

    Sending both in one request returns HTTP 400.
    """
    m = _GEMINI_RE.search(model.lower())
    return m is not None and int(m.group(1)) >= 3  # noqa: PLR2004


def gemini_thinking_level(effort: str | None) -> str | None:
    if effort is None:
        return None
    return {"minimal": "minimal", "low": "low", "medium": "medium"}.get(effort, "high")


# ---------------------------------------------------------------------------
# Table lookup (pricing / context limits)
# ---------------------------------------------------------------------------

_REGION_PREFIX_RE = re.compile(r"^(?:us|eu|apac|ap|global|us-gov|ca|jp|au)\.")
_VENDOR_PREFIX_RE = re.compile(
    r"^(?:anthropic|amazon|meta|mistral|cohere|ai21|deepseek|openai|qwen|google)\."
)
_DATE_SUFFIX_RE = re.compile(r"-\d{8}$")


def lookup_model(table: Mapping[str, _V], model: str) -> _V | None:
    """Find *model* in *table*, tolerating provider decorations.

    Tries, in order: the exact id; the id without Bedrock region / vendor
    prefixes, ARN path, ``-v1:0`` and ``@date`` suffixes; then without a
    trailing ``-YYYYMMDD`` snapshot date.  So
    ``us.anthropic.claude-sonnet-4-5-20250929-v1:0`` finds
    ``claude-sonnet-4-5-20250929``.
    """
    if model in table:
        return table[model]
    name = model.strip().rsplit("/", 1)[-1].split("@", 1)[0]
    name = re.sub(r"-v\d+(:\d+)?$", "", name)
    name = _REGION_PREFIX_RE.sub("", name)
    name = _VENDOR_PREFIX_RE.sub("", name)
    if name in table:
        return table[name]
    undated = _DATE_SUFFIX_RE.sub("", name)
    if undated in table:
        return table[undated]
    return None
