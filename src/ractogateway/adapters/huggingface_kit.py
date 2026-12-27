"""HuggingFace Inference adapter — cloud and local TGI/vLLM servers.

Requires the ``huggingface_hub`` package::

    pip install ractogateway[huggingface]

Set ``HF_TOKEN`` (or ``HUGGINGFACE_TOKEN``) in the environment for the
HuggingFace Inference API.  For local servers (TGI / vLLM) pass
``base_url`` and omit the token.
"""

from __future__ import annotations

import os
from typing import Any, ClassVar

from ractogateway.adapters._request import (
    OpenAIStyleAdapter,
    drop_reasoning_kwargs,
    parse_tool_calls,
    token_usage,
)
from ractogateway.adapters.base import ChatTurn, FinishReason, LLMResponse
from ractogateway.prompts.engine import RactoPrompt
from ractogateway.tools.registry import ToolRegistry


def _require_huggingface_hub() -> Any:
    """Lazily import huggingface_hub — raises a friendly error if not installed."""
    try:
        import huggingface_hub
    except ImportError as exc:
        raise ImportError(
            "The 'huggingface_hub' package is required for HuggingFaceLLMKit. "
            "Install it with:  pip install ractogateway[huggingface]"
        ) from exc
    return huggingface_hub


class HuggingFaceLLMKit(OpenAIStyleAdapter):
    """Low-level adapter for HuggingFace Inference API and local TGI/vLLM servers.

    Uses ``InferenceClient.chat_completion()`` (OpenAI-compatible endpoint) so
    it works with any chat-capable model hosted on HF or self-hosted via TGI /
    vLLM / Llama.cpp.

    Parameters
    ----------
    model:
        HuggingFace model repo ID
        (e.g. ``"meta-llama/Llama-3.2-3B-Instruct"``).
        For local servers set ``base_url`` and this can be any identifier the
        server understands (often ``"tgi"`` for TGI's default endpoint).
    api_key:
        HuggingFace token.  Falls back to ``HF_TOKEN`` then
        ``HUGGINGFACE_TOKEN`` environment variables.
    base_url:
        Custom endpoint URL.  When supplied, requests are sent there instead
        of the HF Inference API (useful for local TGI / vLLM deployments).
    """

    provider: str = "huggingface"

    _FINISH_REASONS: ClassVar[dict[str, FinishReason]] = {
        "tool_calls": FinishReason.TOOL_CALL,
        "length": FinishReason.LENGTH,
    }

    def __init__(
        self,
        model: str = "meta-llama/Llama-3.2-3B-Instruct",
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

    def _resolve_token(self) -> str | None:
        """Return the first available HF token from kwargs or env vars."""
        return self.api_key or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")

    def _make_client(self, *, async_: bool = False) -> Any:
        """Return a sync or async HuggingFace InferenceClient."""
        from ractogateway.adapters._client_cache import request_timeout

        hf = _require_huggingface_hub()
        params: dict[str, Any] = {"timeout": request_timeout()}
        token = self._resolve_token()
        if token:
            params["token"] = token
        if self.base_url:
            params["base_url"] = self.base_url
        if async_:
            return hf.AsyncInferenceClient(**params)
        return hf.InferenceClient(**params)

    # ------------------------------------------------------------------
    # Response normalisation
    # ------------------------------------------------------------------

    def _send(self, client: Any, request: dict[str, Any]) -> Any:
        return client.chat_completion(**request)

    def _normalise(self, response: Any) -> LLMResponse:
        """Map a HuggingFace ChatCompletionOutput to a unified LLMResponse."""
        choice = response.choices[0]
        raw = getattr(response, "usage", None)
        usage: dict[str, int] = {}
        if raw is not None:
            usage = token_usage(
                getattr(raw, "prompt_tokens", 0),
                getattr(raw, "completion_tokens", 0),
                getattr(raw, "total_tokens", 0) or 0,
            )
        return self._build_response(
            content=getattr(choice.message, "content", None) or None,
            tool_calls=parse_tool_calls(choice.message),
            finish_reason=self._map_finish_reason(choice.finish_reason),
            usage=usage,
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
        """Build the kwargs dict for ``client.chat_completion(**request)``."""
        # No portable reasoning controls on this API.
        drop_reasoning_kwargs(kwargs)
        messages = self._build_messages(prompt, user_message, history, kwargs)
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools and len(tools) > 0:
            request["tools"] = self.translate_tools(tools)
        request.update(kwargs)
        return request
