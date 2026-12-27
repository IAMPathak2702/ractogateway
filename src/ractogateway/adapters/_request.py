"""Request / response flow shared by the provider adapters.

:class:`RequestAdapter` runs *build the request, send it, normalise the reply*
once for sync and async.  :class:`OpenAIStyleAdapter` adds the function-calling
format that OpenAI, Hugging Face and Ollama have in common.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, ClassVar

from ractogateway.adapters._tool_messages import openai_tool_messages, pop_tool_kwargs
from ractogateway.adapters.base import (
    BaseLLMAdapter,
    ChatTurn,
    FinishReason,
    LLMResponse,
    ToolCallResult,
)
from ractogateway.exceptions import provider_errors
from ractogateway.prompts.engine import RactoPrompt
from ractogateway.tools.registry import ToolRegistry


class RequestAdapter(BaseLLMAdapter):
    """Adapter defined by ``_build_request``, ``_send`` and ``_normalise``."""

    #: Receives ``tool_exchanges=`` and sends tool results as native messages.
    supports_native_tool_messages: bool = True

    #: Provider stop reasons; anything not listed counts as ``STOP``.
    _FINISH_REASONS: ClassVar[dict[str, FinishReason]] = {}

    @classmethod
    def _map_finish_reason(cls, reason: str | None) -> FinishReason:
        return cls._FINISH_REASONS.get(reason or "", FinishReason.STOP)

    def _build_request(  # pragma: no cover - adapters override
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
        """Keyword arguments for the provider's chat call."""
        raise NotImplementedError

    def _send(self, client: Any, request: dict[str, Any]) -> Any:  # pragma: no cover
        """Make the chat call.  An async client returns an awaitable here."""
        raise NotImplementedError

    async def _asend(self, client: Any, request: dict[str, Any]) -> Any:
        """Async :meth:`_send`; override when the async call is a different one."""
        return await self._send(client, request)

    def _normalise(self, response: Any) -> LLMResponse:  # pragma: no cover
        """Map the provider's reply to an :class:`LLMResponse`."""
        raise NotImplementedError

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
        """Execute a chat request synchronously."""
        kwargs.update(history=history, tools=tools, temperature=temperature, max_tokens=max_tokens)
        client = self._shared_client()
        request = self._build_request(prompt, user_message, **kwargs)
        with provider_errors(self.provider):
            response = self._send(client, request)
        return self._normalise(response)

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
        """Execute a chat request asynchronously."""
        kwargs.update(history=history, tools=tools, temperature=temperature, max_tokens=max_tokens)
        client = self._shared_client(async_=True)
        request = self._build_request(prompt, user_message, **kwargs)
        with provider_errors(self.provider):
            response = await self._asend(client, request)
        return self._normalise(response)


class OpenAIStyleAdapter(RequestAdapter):
    """Adapter for APIs that use OpenAI's message and function-calling format."""

    def translate_tools(self, registry: ToolRegistry) -> list[dict[str, Any]]:
        """Convert registry schemas to OpenAI function-calling format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": schema.name,
                    "description": schema.description,
                    "parameters": schema.to_json_schema(),
                },
            }
            for schema in registry.schemas
        ]

    def _build_messages(
        self,
        prompt: RactoPrompt,
        user_message: str,
        history: list[ChatTurn] | None,
        kwargs: dict[str, Any],
        *,
        image_format: str = "openai",
        tool_messages: Callable[[list[Any]], list[dict[str, Any]]] = openai_tool_messages,
    ) -> list[dict[str, Any]]:
        """System prompt, history, user message and tool turns.

        Takes ``attachments`` and the tool-turn arguments out of *kwargs*.
        """
        exchanges, followup = pop_tool_kwargs(kwargs)
        attachments = list(kwargs.pop("attachments", None) or [])
        system, *rest = prompt.to_messages(
            user_message, attachments=attachments, provider=image_format
        )
        messages = [system, *history_messages(history), *rest, *tool_messages(exchanges)]
        if followup:
            messages.append({"role": "user", "content": followup})
        return messages


def history_messages(history: list[ChatTurn] | None) -> list[dict[str, Any]]:
    """Prior turns as plain role / content messages."""
    return [{"role": turn["role"], "content": turn["content"]} for turn in history or []]


def drop_reasoning_kwargs(kwargs: dict[str, Any]) -> None:
    """Remove reasoning controls for APIs that would reject the unknown keywords."""
    for key in ("native_thinking", "thinking_budget", "reasoning_effort"):
        kwargs.pop(key, None)


def parse_tool_arguments(raw: Any) -> dict[str, Any]:
    """Tool-call arguments as a dict; malformed / non-object JSON is kept under ``_raw``."""
    if not raw:
        return {}
    if not isinstance(raw, str):
        return dict(raw)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"_raw": raw}
    return parsed if isinstance(parsed, dict) else {"_raw": raw}


def parse_tool_calls(message: Any) -> list[ToolCallResult]:
    """Tool calls of an OpenAI-style response message."""
    return [
        ToolCallResult(
            id=str(getattr(call, "id", "") or ""),
            name=str(call.function.name),
            arguments=parse_tool_arguments(getattr(call.function, "arguments", None)),
        )
        for call in getattr(message, "tool_calls", None) or []
    ]


def token_usage(prompt: Any, completion: Any, total: Any = None, **extra: Any) -> dict[str, int]:
    """Usage dict from provider counters; *extra* counters are left out when zero."""
    usage = {"prompt_tokens": int(prompt or 0), "completion_tokens": int(completion or 0)}
    usage["total_tokens"] = int(total or 0) if total is not None else sum(usage.values())
    usage.update({key: n for key, n in extra.items() if isinstance(n, int) and n})
    return usage


__all__ = [
    "OpenAIStyleAdapter",
    "RequestAdapter",
    "drop_reasoning_kwargs",
    "history_messages",
    "parse_tool_arguments",
    "parse_tool_calls",
    "token_usage",
]
