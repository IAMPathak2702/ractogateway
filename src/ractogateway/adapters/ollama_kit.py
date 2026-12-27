"""Ollama adapter — local model inference via the Ollama REST API.

Requires the ``ollama`` Python package::

    pip install ractogateway[ollama]

The Ollama server must be running locally (default: ``http://localhost:11434``).
Pull a model first::

    ollama pull llama3.2
"""

from __future__ import annotations

from typing import Any, ClassVar

from ractogateway.adapters._request import (
    OpenAIStyleAdapter,
    drop_reasoning_kwargs,
    parse_tool_calls,
    token_usage,
)
from ractogateway.adapters._tool_messages import ollama_tool_messages
from ractogateway.adapters.base import ChatTurn, FinishReason, LLMResponse, ToolCallResult
from ractogateway.prompts.engine import RactoPrompt
from ractogateway.tools.registry import ToolRegistry


def _require_ollama() -> Any:
    """Lazily import ollama — raises a friendly error if not installed."""
    try:
        import ollama
    except ImportError as exc:
        raise ImportError(
            "The 'ollama' package is required for OllamaLLMKit. "
            "Install it with:  pip install ractogateway[ollama]"
        ) from exc
    return ollama


class OllamaLLMKit(OpenAIStyleAdapter):
    """Low-level adapter for the Ollama local-inference REST API.

    Parameters
    ----------
    model:
        Model name as reported by ``ollama list``
        (e.g. ``"llama3.2"``, ``"mistral"``, ``"gemma3"``).
    base_url:
        Ollama server base URL.  Defaults to ``http://localhost:11434``.
    num_ctx:
        Context window in tokens (prompt + answer).  ``None`` keeps the
        server's default, which can be the model's maximum and need far more
        memory than the model itself.
    """

    provider: str = "ollama"

    _FINISH_REASONS: ClassVar[dict[str, FinishReason]] = {
        "tool_calls": FinishReason.TOOL_CALL,
        "length": FinishReason.LENGTH,
    }

    def __init__(
        self,
        model: str = "llama3.2",
        *,
        base_url: str = "http://localhost:11434",
        num_ctx: int | None = None,
        **kwargs: Any,
    ) -> None:
        if num_ctx is not None and num_ctx < 1:
            raise ValueError(f"num_ctx must be a positive number of tokens, got {num_ctx}.")
        super().__init__(model, api_key=None, **kwargs)
        self.base_url = base_url
        self.num_ctx = num_ctx

    # ------------------------------------------------------------------
    # Client helpers
    # ------------------------------------------------------------------

    def _make_client(self, *, async_: bool = False) -> Any:
        """Return a sync or async Ollama client bound to *base_url*."""
        from ractogateway.adapters._client_cache import request_timeout

        ollama = _require_ollama()
        params: dict[str, Any] = {"host": self.base_url, "timeout": request_timeout()}
        if async_:
            return ollama.AsyncClient(**params)
        return ollama.Client(**params)

    # ------------------------------------------------------------------
    # Response normalisation
    # ------------------------------------------------------------------

    def _send(self, client: Any, request: dict[str, Any]) -> Any:
        return client.chat(**request)

    def _normalise(self, response: Any) -> LLMResponse:
        """Map an Ollama ChatResponse to a unified LLMResponse."""
        content, tool_calls, finish_reason, usage = self._read_reply(response)
        return self._build_response(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            raw=response,
        )

    @classmethod
    def _read_reply(
        cls, reply: Any
    ) -> tuple[str | None, list[ToolCallResult], FinishReason, dict[str, int]]:
        """Text, tool calls, finish reason and usage of a reply or final stream event."""
        tool_calls = parse_tool_calls(reply.message)
        finish = cls._map_finish_reason(getattr(reply, "done_reason", None))
        prompt = getattr(reply, "prompt_eval_count", None)
        completion = getattr(reply, "eval_count", None)
        return (
            getattr(reply.message, "content", None) or None,
            tool_calls,
            FinishReason.TOOL_CALL if tool_calls else finish,
            {} if prompt is None and completion is None else token_usage(prompt, completion),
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
        """Build the kwargs dict for ``client.chat(**request)``."""
        # No portable reasoning controls on this API.
        drop_reasoning_kwargs(kwargs)
        messages = self._build_messages(
            prompt,
            user_message,
            history,
            kwargs,
            image_format="ollama",
            tool_messages=ollama_tool_messages,
        )
        options: dict[str, Any] = {"temperature": temperature, "num_predict": max_tokens}
        if self.num_ctx is not None:
            options["num_ctx"] = self.num_ctx
        # Per-request options extend the defaults instead of replacing them.
        options.update(kwargs.pop("options", None) or {})
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "options": options,
        }
        if tools and len(tools) > 0:
            request["tools"] = self.translate_tools(tools)
        request.update(kwargs)
        return request
