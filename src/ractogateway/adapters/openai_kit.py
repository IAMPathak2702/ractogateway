"""OpenAI / Azure OpenAI adapter."""

from __future__ import annotations

import os
from typing import Any, ClassVar

from pydantic import BaseModel

from ractogateway._model_caps import is_openai_reasoning_model, openai_effort
from ractogateway.adapters._openai_schema import build_response_format
from ractogateway.adapters._request import OpenAIStyleAdapter, parse_tool_calls, token_usage
from ractogateway.adapters.base import ChatTurn, FinishReason, LLMResponse
from ractogateway.prompts.engine import RactoPrompt
from ractogateway.tools.registry import ToolRegistry


def _require_openai() -> Any:
    try:
        import openai
    except ImportError as exc:
        raise ImportError(
            "The 'openai' package is required for OpenAILLMKit. "
            "Install it with:  pip install ractogateway[openai]"
        ) from exc
    return openai


class OpenAILLMKit(OpenAIStyleAdapter):
    """Adapter for the OpenAI Chat Completions API.

    Parameters
    ----------
    model:
        Model name (e.g. ``"gpt-4o"``, ``"gpt-4o-mini"``).
    api_key:
        OpenAI API key.  Falls back to ``OPENAI_API_KEY`` env var.
    base_url:
        Optional custom base URL (for Azure OpenAI or proxies).
    """

    provider: str = "openai"

    _FINISH_REASONS: ClassVar[dict[str, FinishReason]] = {
        "tool_calls": FinishReason.TOOL_CALL,
        "length": FinishReason.LENGTH,
        "content_filter": FinishReason.CONTENT_FILTER,
    }

    def __init__(
        self,
        model: str = "gpt-4o",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, api_key=api_key, **kwargs)
        self.base_url = base_url

    # ------------------------------------------------------------------
    # Client helpers
    # ------------------------------------------------------------------

    def _make_client(self, *, async_: bool = False) -> Any:
        openai = _require_openai()
        key = self.api_key or os.environ.get("OPENAI_API_KEY")
        params: dict[str, Any] = self._sdk_retry_kwargs()
        if key:
            params["api_key"] = key
        if self.base_url:
            params["base_url"] = self.base_url
        if async_:
            return openai.AsyncOpenAI(**params)
        return openai.OpenAI(**params)

    # ------------------------------------------------------------------
    # Response normalisation
    # ------------------------------------------------------------------

    def _send(self, client: Any, request: dict[str, Any]) -> Any:
        return client.chat.completions.create(**request)

    def _normalise(self, response: Any) -> LLMResponse:
        choice = response.choices[0]
        return self._build_response(
            content=choice.message.content,
            tool_calls=parse_tool_calls(choice.message),
            finish_reason=self._map_finish_reason(choice.finish_reason),
            usage=openai_usage(response.usage),
            raw=response,
        )

    # ------------------------------------------------------------------
    # Request building
    # ------------------------------------------------------------------

    def _build_request(
        self,
        prompt: RactoPrompt,
        user_message: str,
        *,
        history: list[ChatTurn] | None = None,
        tools: ToolRegistry | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> dict[str, Any]:
        native_thinking = bool(kwargs.pop("native_thinking", False))
        kwargs.pop("thinking_budget", None)
        effort = openai_effort(kwargs.pop("reasoning_effort", None))
        reasoning = is_openai_reasoning_model(self.model)
        messages = self._build_messages(prompt, user_message, history, kwargs)
        request: dict[str, Any] = {"model": self.model, "messages": messages}
        if reasoning:
            # o-series / GPT-5+: ``max_tokens`` is rejected (use
            # ``max_completion_tokens``, which also covers hidden reasoning
            # tokens) and only the default temperature is accepted.
            request["max_completion_tokens"] = max_tokens
            if effort is None and native_thinking:
                effort = "high"
            if effort is not None:
                request["reasoning_effort"] = effort
        else:
            request["temperature"] = temperature
            request["max_tokens"] = max_tokens
        if tools and len(tools) > 0:
            request["tools"] = self.translate_tools(tools)

        # Use OpenAI Structured Outputs when the output_format is a Pydantic model.
        # build_response_format validates and sanitises the schema *before* the API
        # call so that incompatible Pydantic keywords (default, minimum, anyOf issues
        # etc.) raise a clear ValueError here rather than an opaque API rejection.
        # Users can override by passing ``response_format=...`` in kwargs.
        if (
            "response_format" not in kwargs
            and isinstance(prompt.output_format, type)
            and issubclass(prompt.output_format, BaseModel)
        ):
            request["response_format"] = build_response_format(prompt.output_format)

        request.update(kwargs)
        return request


def openai_usage(raw: Any) -> dict[str, int]:
    """Token usage of a chat completion or of a stream's usage event."""
    if not raw:
        return {}
    completion = getattr(raw, "completion_tokens_details", None)
    prompt = getattr(raw, "prompt_tokens_details", None)
    return token_usage(
        raw.prompt_tokens,
        raw.completion_tokens,
        raw.total_tokens,
        reasoning_tokens=getattr(completion, "reasoning_tokens", 0),
        cache_read_tokens=getattr(prompt, "cached_tokens", 0),
    )
