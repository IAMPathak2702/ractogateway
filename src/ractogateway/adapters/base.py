"""Base adapter and shared response models.

Every LLM provider adapter inherits from ``BaseLLMAdapter`` and implements
the same interface: tool translation, request building, execution, and
response normalisation.
"""

from __future__ import annotations

import contextvars
import functools
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from pydantic import BaseModel, Field

from ractogateway.pricing import cost_from_usage
from ractogateway.prompts.engine import RactoPrompt
from ractogateway.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from ractogateway.pricing import ModelPricing
    from ractogateway.resilience import RetryPolicy

# ---------------------------------------------------------------------------
# Standardised response model
# ---------------------------------------------------------------------------


class FinishReason(str, Enum):
    """Why the model stopped generating."""

    STOP = "stop"
    TOOL_CALL = "tool_call"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"


class ToolCallResult(BaseModel):
    """A single tool/function call returned by the model."""

    id: str = ""
    name: str
    arguments: dict[str, Any]


class ChatTurn(TypedDict):
    """One prior chat message used as conversational history."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    """Unified, provider-agnostic response envelope.

    Every adapter's ``run()`` method returns one of these, regardless of
    whether the underlying provider is OpenAI, Gemini, or Anthropic.
    """

    content: str | None = Field(
        default=None,
        description="The text content of the response (cleaned of markdown fences).",
    )
    thinking: str | None = Field(
        default=None,
        description=(
            "Native model reasoning / thinking text. "
            "Populated when ``ChatConfig.native_thinking=True`` and the model supports it. "
            "Anthropic: extended thinking block. Google: thought parts."
        ),
    )
    parsed: dict[str, Any] | list[Any] | None = Field(
        default=None,
        description="Auto-parsed JSON when the response is valid JSON.",
    )
    tool_calls: list[ToolCallResult] = Field(
        default_factory=list,
        description="Tool/function calls requested by the model.",
    )
    finish_reason: FinishReason = FinishReason.STOP
    usage: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Token usage breakdown: prompt_tokens (all input, cached included), "
            "completion_tokens, total_tokens, and when the provider reports them "
            "cache_read_tokens, cache_write_tokens and reasoning_tokens."
        ),
    )
    cost_usd: float | None = Field(
        default=None,
        description=(
            "Estimated USD cost of this call from the built-in pricing table "
            "(prompt-cache discounts included). ``None`` when the model is not "
            "in the table or the provider reported no usage."
        ),
    )
    model: str | None = Field(
        default=None,
        description="Model that produced this response, when known.",
    )
    raw: Any = Field(
        default=None,
        description="The raw, unmodified provider response for debugging.",
    )
    cache_hit: bool = Field(
        default=False,
        description=(
            "``True`` when this response was served from an exact or semantic cache. "
            "Cache hits have ``cost_usd == 0.0`` and ``provider_calls == 0``."
        ),
    )
    provider_calls: int = Field(
        default=1,
        ge=0,
        description=(
            "Number of provider API calls behind this response, including "
            "validation retries and tool turns. ``usage`` and ``cost_usd`` are the "
            "sum over all of them."
        ),
    )
    autofilled_fields: list[str] = Field(
        default_factory=list,
        description=(
            "Required fields the library filled with placeholders because the model "
            "omitted them (only when ``ChatConfig.allow_autofill=True``). Non-empty "
            "means ``parsed`` is partial and must not be trusted as model output."
        ),
    )

    model_config = {"arbitrary_types_allowed": True}


def accumulate_response(prev: LLMResponse | None, nxt: LLMResponse) -> LLMResponse:
    """Return *nxt* with usage, cost and call count summed with *prev*.

    Used after every validation retry and tool turn so the final
    :class:`LLMResponse` reports what was actually billed, not only the last
    call.  *nxt* is modified in place and returned.
    """
    if prev is None:
        return nxt
    keys = set(prev.usage) | set(nxt.usage)
    nxt.usage = {k: int(prev.usage.get(k, 0)) + int(nxt.usage.get(k, 0)) for k in keys}
    if prev.cost_usd is not None or nxt.cost_usd is not None:
        nxt.cost_usd = (prev.cost_usd or 0.0) + (nxt.cost_usd or 0.0)
    nxt.provider_calls = prev.provider_calls + nxt.provider_calls
    return nxt


# ---------------------------------------------------------------------------
# Markdown / fence stripping
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(
    r"```(?:json|JSON)?\s*\n?(.*?)\n?\s*```",
    re.DOTALL,
)


def strip_markdown_fences(text: str) -> str:
    """Remove markdown code fences that wrap JSON payloads."""
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def try_parse_json(text: str) -> dict[str, Any] | list[Any] | None:
    """Attempt to parse *text* as JSON after stripping fences.

    Returns ``None`` if the text is not valid JSON or is a JSON primitive
    (number, boolean, string) — only JSON objects and arrays are returned.
    """
    cleaned = strip_markdown_fences(text)
    try:
        result = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        return None
    if isinstance(result, (dict, list)):
        return result
    return None


# ---------------------------------------------------------------------------
# Abstract base adapter
# ---------------------------------------------------------------------------


class BaseLLMAdapter(ABC):
    """Abstract base class that every provider adapter must implement.

    Parameters
    ----------
    model:
        The model identifier (e.g. ``"gpt-4o"``, ``"gemini-2.0-flash"``).
    api_key:
        Provider API key.  When *None*, each concrete adapter should
        fall back to an environment variable.
    """

    provider: str = "base"

    #: Optional retry policy applied to ``run`` / ``arun``.  Kits set it from
    #: their ``retry=`` argument; ``None`` means a single attempt.
    retry_policy: RetryPolicy | None = None

    #: Optional pricing overrides used to compute ``LLMResponse.cost_usd``.
    price_table: dict[str, ModelPricing] | None = None

    #: ``True`` when the adapter accepts ``tool_exchanges=`` and sends tool
    #: results back as native tool messages (see ``adapters._tool_messages``).
    #: Kits fall back to a synthetic user message otherwise.
    supports_native_tool_messages: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Wrap every concrete ``run`` / ``arun`` with the retry policy."""
        super().__init_subclass__(**kwargs)
        if "run" in cls.__dict__ and not getattr(
            cls.__dict__["run"], "__isabstractmethod__", False
        ):
            cls.run = _with_sync_retry(cls.__dict__["run"])  # type: ignore[method-assign]
        if "arun" in cls.__dict__ and not getattr(
            cls.__dict__["arun"], "__isabstractmethod__", False
        ):
            cls.arun = _with_async_retry(cls.__dict__["arun"])  # type: ignore[method-assign]

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self._extra = kwargs

    # ------------------------------------------------------------------
    # Client reuse
    # ------------------------------------------------------------------

    def _make_client(self, *, async_: bool = False) -> Any:  # pragma: no cover
        """Build a new provider SDK client.  Concrete adapters override this."""
        raise NotImplementedError

    def _shared_client(self, *, async_: bool = False) -> Any:
        """Cached SDK client: one sync client, one async client per event loop.

        Avoids a new connection pool and TLS handshake per request.
        """
        from ractogateway.adapters._client_cache import cache_for

        cache = cache_for(self)
        if async_:
            return cache.async_(lambda: self._make_client(async_=True))
        return cache.sync(lambda: self._make_client(async_=False))

    def _sdk_retry_kwargs(self) -> dict[str, Any]:
        """``timeout`` and, when a RetryPolicy owns retries, ``max_retries=0``.

        Without this, SDK-level retries (2 by default for OpenAI / Anthropic)
        multiply with :class:`~ractogateway.resilience.RetryPolicy` attempts.
        """
        from ractogateway.adapters._client_cache import request_timeout

        kw: dict[str, Any] = {}
        timeout = request_timeout()
        if timeout is not None:
            kw["timeout"] = timeout
        if self.retry_policy is not None:
            kw["max_retries"] = 0
        return kw

    # ------------------------------------------------------------------
    # Tool translation
    # ------------------------------------------------------------------

    @abstractmethod
    def translate_tools(
        self,
        registry: ToolRegistry,
    ) -> list[dict[str, Any]]:
        """Convert canonical ``ToolSchema`` objects into the provider's
        native tool/function-calling format.
        """

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    @abstractmethod
    def run(
        self,
        prompt: RactoPrompt,
        user_message: str,
        *,
        history: list[ChatTurn] | None = None,
        tools: ToolRegistry | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> LLMResponse:
        """Execute a prompt against the provider and return a normalised response."""

    @abstractmethod
    async def arun(
        self,
        prompt: RactoPrompt,
        user_message: str,
        *,
        history: list[ChatTurn] | None = None,
        tools: ToolRegistry | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> LLMResponse:
        """Async variant of ``run()``."""

    # ------------------------------------------------------------------
    # Helpers available to subclasses
    # ------------------------------------------------------------------

    def _build_response(
        self,
        *,
        content: str | None = None,
        thinking: str | None = None,
        tool_calls: list[ToolCallResult] | None = None,
        finish_reason: FinishReason = FinishReason.STOP,
        usage: dict[str, int] | None = None,
        raw: Any = None,
    ) -> LLMResponse:
        """Construct an ``LLMResponse`` with automatic JSON parsing."""
        parsed = None
        if content:
            content = strip_markdown_fences(content)
            parsed = try_parse_json(content)

        usage = usage or {}
        return LLMResponse(
            content=content,
            thinking=thinking,
            parsed=parsed,
            tool_calls=tool_calls or [],
            finish_reason=finish_reason,
            usage=usage,
            cost_usd=cost_from_usage(self.model, usage, self.price_table),
            model=self.model,
            raw=raw,
        )


# ---------------------------------------------------------------------------
# Retry wrappers (installed by BaseLLMAdapter.__init_subclass__)
# ---------------------------------------------------------------------------

#: True while a retry loop is running in this thread / task, so a nested
#: ``super().run()`` call does not multiply the attempts.
_RETRY_ACTIVE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "racto_retry_active", default=False
)


def _with_sync_retry(fn: Callable[..., LLMResponse]) -> Callable[..., LLMResponse]:
    if getattr(fn, "_racto_retry_wrapped", False):
        return fn

    @functools.wraps(fn)
    def wrapper(self: BaseLLMAdapter, *args: Any, **kwargs: Any) -> LLMResponse:
        policy = self.retry_policy
        # A subclass calling super().run() must not multiply the attempts.
        if policy is None or _RETRY_ACTIVE.get():
            return fn(self, *args, **kwargs)
        from ractogateway.resilience import retry_call

        token = _RETRY_ACTIVE.set(True)
        try:
            return retry_call(lambda: fn(self, *args, **dict(kwargs)), policy)
        finally:
            _RETRY_ACTIVE.reset(token)

    wrapper._racto_retry_wrapped = True  # type: ignore[attr-defined]
    return wrapper


def _with_async_retry(fn: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(fn, "_racto_retry_wrapped", False):
        return fn

    @functools.wraps(fn)
    async def wrapper(self: BaseLLMAdapter, *args: Any, **kwargs: Any) -> LLMResponse:
        policy = self.retry_policy
        if policy is None or _RETRY_ACTIVE.get():
            result: LLMResponse = await fn(self, *args, **kwargs)
            return result
        from ractogateway.resilience import aretry_call

        async def _once() -> LLMResponse:
            out: LLMResponse = await fn(self, *args, **dict(kwargs))
            return out

        token = _RETRY_ACTIVE.set(True)
        try:
            return await aretry_call(_once, policy)
        finally:
            _RETRY_ACTIVE.reset(token)

    wrapper._racto_retry_wrapped = True  # type: ignore[attr-defined]
    return wrapper
