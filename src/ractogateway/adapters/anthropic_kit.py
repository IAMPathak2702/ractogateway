"""Anthropic Claude adapter."""

from __future__ import annotations

import os
from typing import Any

from ractogateway._model_caps import (
    anthropic_caps,
    anthropic_effort,
    anthropic_thinking_param,
)
from ractogateway.adapters._tool_messages import anthropic_tool_messages, pop_tool_kwargs
from ractogateway.adapters.base import (
    BaseLLMAdapter,
    ChatTurn,
    FinishReason,
    LLMResponse,
    ToolCallResult,
)
from ractogateway.exceptions import RactoGatewayError, _wrap_provider_error
from ractogateway.prompts.engine import RactoPrompt
from ractogateway.tools.registry import ToolRegistry


def _require_anthropic() -> Any:
    try:
        import anthropic
    except ImportError as exc:
        raise ImportError(
            "The 'anthropic' package is required for AnthropicLLMKit. "
            "Install it with:  pip install ractogateway[anthropic]"
        ) from exc
    return anthropic


#: Platforms the Anthropic SDK can reach Claude through.
ANTHROPIC_PLATFORMS: tuple[str, ...] = ("anthropic", "bedrock", "vertex", "foundry")


def _append_followup(messages: list[dict[str, Any]], followup: str | None) -> list[dict[str, Any]]:
    """Add *followup* as a text block on the last user turn (roles must alternate)."""
    if not followup:
        return messages
    last = messages[-1]
    if last.get("role") == "user":
        content = last["content"]
        blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
        messages[-1] = {"role": "user", "content": [*blocks, {"type": "text", "text": followup}]}
    else:
        messages.append({"role": "user", "content": followup})
    return messages


def make_anthropic_client(
    *,
    platform: str = "anthropic",
    api_key: str | None = None,
    async_: bool = False,
    client_kwargs: dict[str, Any] | None = None,
) -> Any:
    """Build an Anthropic SDK client for the requested *platform*.

    * ``"anthropic"`` — first-party API (``ANTHROPIC_API_KEY``).
    * ``"bedrock"`` — Claude on Amazon Bedrock. Uses the Messages-API Bedrock
      client (``AnthropicBedrockMantle``) when the installed SDK has it, else
      the legacy ``AnthropicBedrock`` client. Pass ``aws_region`` etc. via
      *client_kwargs*; standard AWS credential resolution applies.
    * ``"vertex"`` — Google Cloud Vertex AI (``project_id``, ``region``).
    * ``"foundry"`` — Microsoft Foundry (``api_key``, ``resource``).
    """
    anthropic = _require_anthropic()
    kw: dict[str, Any] = dict(client_kwargs or {})
    prefix = "Async" if async_ else ""

    if platform == "anthropic":
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if key:
            kw.setdefault("api_key", key)
        return getattr(anthropic, f"{prefix}Anthropic")(**kw)

    if platform == "bedrock":
        cls = getattr(anthropic, f"{prefix}AnthropicBedrockMantle", None)
        if cls is None:  # older SDKs: legacy bedrock-runtime client
            cls = getattr(anthropic, f"{prefix}AnthropicBedrock", None)
        if cls is None:
            raise ImportError(
                "Your 'anthropic' package has no Bedrock client. Upgrade with:  "
                "pip install -U 'anthropic[bedrock]'"
            )
        region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        if region:
            kw.setdefault("aws_region", region)
        return cls(**kw)

    if platform == "vertex":
        cls = getattr(anthropic, f"{prefix}AnthropicVertex", None)
        if cls is None:
            raise ImportError("Install Vertex support with:  pip install 'anthropic[vertex]'")
        return cls(**kw)

    if platform == "foundry":
        cls = getattr(anthropic, f"{prefix}AnthropicFoundry", None)
        if cls is None:
            raise ImportError("Your 'anthropic' package has no Foundry client; upgrade it.")
        if api_key:
            kw.setdefault("api_key", api_key)
        return cls(**kw)

    raise ValueError(
        f"Unknown Anthropic platform {platform!r}. Expected one of: {ANTHROPIC_PLATFORMS}."
    )


def _int_attr(obj: Any, name: str) -> int:
    """Read an optional integer usage field (``None`` / missing / non-int → 0)."""
    value = getattr(obj, name, 0)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


class AnthropicLLMKit(BaseLLMAdapter):
    """Adapter for the Anthropic Messages API.

    Parameters
    ----------
    model:
        Model name (e.g. ``"claude-opus-5-5"``). On Bedrock use the Bedrock
        model ID (e.g. ``"anthropic.claude-opus-5-5"``).
    api_key:
        Anthropic API key.  Falls back to ``ANTHROPIC_API_KEY`` env var.
    platform:
        ``"anthropic"`` (default), ``"bedrock"``, ``"vertex"`` or ``"foundry"``.
    client_kwargs:
        Extra keyword arguments for the SDK client constructor
        (e.g. ``{"aws_region": "us-east-1"}`` or ``{"project_id": ..., "region": ...}``).
    """

    provider: str = "anthropic"
    #: Receives ``tool_exchanges=`` and sends tool results as native messages.
    supports_native_tool_messages: bool = True

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        api_key: str | None = None,
        platform: str = "anthropic",
        client_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if platform not in ANTHROPIC_PLATFORMS:
            raise ValueError(
                f"Unknown Anthropic platform {platform!r}. Expected one of: {ANTHROPIC_PLATFORMS}."
            )
        super().__init__(model, api_key=api_key, **kwargs)
        self.platform = platform
        self.client_kwargs = dict(client_kwargs or {})

    # ------------------------------------------------------------------
    # Client helpers
    # ------------------------------------------------------------------

    def _make_client(self, *, async_: bool = False) -> Any:
        # User-supplied client_kwargs win over the timeout / retry defaults.
        return make_anthropic_client(
            platform=self.platform,
            api_key=self.api_key,
            async_=async_,
            client_kwargs={**self._sdk_retry_kwargs(), **(self.client_kwargs or {})},
        )

    # ------------------------------------------------------------------
    # Tool translation
    # ------------------------------------------------------------------

    def translate_tools(self, registry: ToolRegistry) -> list[dict[str, Any]]:
        """Convert registry schemas to Anthropic tool format."""
        tools: list[dict[str, Any]] = []
        for schema in registry.schemas:
            tools.append(
                {
                    "name": schema.name,
                    "description": schema.description,
                    "input_schema": schema.to_json_schema(),
                }
            )
        return tools

    # ------------------------------------------------------------------
    # Response normalisation
    # ------------------------------------------------------------------

    @staticmethod
    def _map_finish_reason(stop_reason: str | None) -> FinishReason:
        mapping: dict[str | None, FinishReason] = {
            "end_turn": FinishReason.STOP,
            "tool_use": FinishReason.TOOL_CALL,
            "max_tokens": FinishReason.LENGTH,
            "model_context_window_exceeded": FinishReason.LENGTH,
            "stop_sequence": FinishReason.STOP,
            "pause_turn": FinishReason.STOP,
            # Safety classifiers declined the request (HTTP 200).
            "refusal": FinishReason.CONTENT_FILTER,
        }
        return mapping.get(stop_reason, FinishReason.STOP)

    def _normalise(self, response: Any) -> LLMResponse:
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[ToolCallResult] = []

        for block in response.content:
            if block.type == "thinking":
                thinking_parts.append(block.thinking)
            elif block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCallResult(
                        id=block.id,
                        name=block.name,
                        arguments=block.input if isinstance(block.input, dict) else {},
                    )
                )

        content = "\n".join(text_parts) if text_parts else None
        thinking = "\n".join(thinking_parts) if thinking_parts else None

        # Usage
        usage: dict[str, int] = {}
        if response.usage:
            # Anthropic's input_tokens excludes cached tokens; prompt_tokens is
            # normalised to ALL input so it means the same for every provider.
            cache_read = _int_attr(response.usage, "cache_read_input_tokens")
            cache_write = _int_attr(response.usage, "cache_creation_input_tokens")
            prompt_tokens = response.usage.input_tokens + cache_read + cache_write
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": prompt_tokens + response.usage.output_tokens,
            }
            if cache_read:
                usage["cache_read_tokens"] = cache_read
            if cache_write:
                usage["cache_write_tokens"] = cache_write

        return self._build_response(
            content=content,
            thinking=thinking,
            tool_calls=tool_calls,
            finish_reason=self._map_finish_reason(response.stop_reason),
            usage=usage,
            raw=response,
        )

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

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
        client = self._shared_client()
        request = self._build_request(
            prompt,
            user_message,
            history=history,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        try:
            response = client.messages.create(**request)
        except RactoGatewayError:
            raise
        except Exception as exc:
            raise _wrap_provider_error(exc, "anthropic") from exc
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
        client = self._shared_client(async_=True)
        request = self._build_request(
            prompt,
            user_message,
            history=history,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        try:
            response = await client.messages.create(**request)
        except RactoGatewayError:
            raise
        except Exception as exc:
            raise _wrap_provider_error(exc, "anthropic") from exc
        return self._normalise(response)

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
        thinking_budget = int(kwargs.pop("thinking_budget", 10000))
        caps = anthropic_caps(self.model)
        effort = anthropic_effort(caps, kwargs.pop("reasoning_effort", None))
        prompt_caching = bool(kwargs.pop("prompt_caching", False))
        exchanges, followup = pop_tool_kwargs(kwargs)
        system_prompt = prompt.compile()
        _atts = list(kwargs.pop("attachments", None) or [])
        _tmp = prompt.to_messages(user_message, attachments=_atts, provider="anthropic")
        user_content: Any = _tmp[1]["content"]
        history_msgs = (
            [{"role": t["role"], "content": t["content"]} for t in history] if history else []
        )
        request: dict[str, Any] = {
            "model": self.model,
            "system": system_prompt,
            "messages": _append_followup(
                [
                    *history_msgs,
                    {"role": "user", "content": user_content},
                    *anthropic_tool_messages(exchanges),
                ],
                followup,
            ),
            "max_tokens": max_tokens,
        }
        thinking = anthropic_thinking_param(
            caps,
            native_thinking=native_thinking,
            thinking_budget=thinking_budget,
            max_tokens=max_tokens,
        )
        if thinking is not None:
            request["thinking"] = thinking
        if caps.sampling_params:
            # Budget-based extended thinking requires temperature=1.
            budget_mode = thinking is not None and thinking.get("type") == "enabled"
            request["temperature"] = 1 if budget_mode else temperature
        else:
            # Current models reject temperature/top_p/top_k with HTTP 400.
            for key in ("temperature", "top_p", "top_k"):
                kwargs.pop(key, None)
        if effort is not None:
            output_config = dict(kwargs.pop("output_config", None) or {})
            output_config.setdefault("effort", effort)
            request["output_config"] = output_config
        if tools and len(tools) > 0:
            request["tools"] = self.translate_tools(tools)
        if prompt_caching:
            # Cache breakpoint after the system prompt (and after the tool
            # list, which is rendered before it) — repeated calls with the
            # same prefix are billed at the cache-read rate.
            request["system"] = [
                {"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}
            ]
            if request.get("tools"):
                last_tool = dict(request["tools"][-1])
                last_tool["cache_control"] = {"type": "ephemeral"}
                request["tools"] = [*request["tools"][:-1], last_tool]
        request.update(kwargs)
        return request
