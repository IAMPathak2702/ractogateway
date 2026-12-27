"""Google Gemini adapter (using the ``google-genai`` SDK)."""

from __future__ import annotations

import os
from typing import Any

from ractogateway._model_caps import gemini_thinking_level, gemini_uses_thinking_level
from ractogateway.adapters._request import RequestAdapter, token_usage
from ractogateway.adapters._tool_messages import google_tool_contents, pop_tool_kwargs
from ractogateway.adapters.base import ChatTurn, FinishReason, LLMResponse, ToolCallResult
from ractogateway.prompts.engine import RactoPrompt
from ractogateway.tools.registry import ToolRegistry


def _require_genai() -> Any:
    try:
        from google import genai
    except ImportError as exc:
        raise ImportError(
            "The 'google-genai' package is required for GoogleLLMKit. "
            "Install it with:  pip install ractogateway[google]"
        ) from exc
    return genai


def build_google_contents(
    history: list[ChatTurn] | None,
    user_message: str,
    attachments: list[Any] | None = None,
) -> Any:
    """Build a Gemini ``contents`` value that includes prior conversation turns.

    When *history* is empty or ``None`` and there are no *attachments* a plain
    string is returned (identical to the single-turn behaviour).  With history
    or image attachments a list of ``types.Content`` objects is returned so the
    model sees the full conversation context.

    Gemini uses ``"model"`` where OpenAI/Anthropic use ``"assistant"``.
    Image attachments are embedded as ``Part.from_bytes`` inline data parts.
    """
    from google.genai import types

    files = attachments or []
    image_parts: list[Any] = [
        types.Part.from_bytes(data=f.data, mime_type=f.mime_type) for f in files if f.is_image
    ]

    if not history and not image_parts:
        return user_message

    user_parts: list[Any] = [types.Part(text=user_message), *image_parts]

    if not history:
        return [types.Content(role="user", parts=user_parts)]

    contents: list[Any] = []
    for turn in history:
        role = "model" if turn["role"] == "assistant" else turn["role"]
        contents.append(types.Content(role=role, parts=[types.Part(text=turn["content"])]))
    contents.append(types.Content(role="user", parts=user_parts))
    return contents


def _with_tool_turns(contents: Any, exchanges: list[Any], followup: str | None) -> Any:
    """Append native function-call / function-response turns (and a follow-up text)."""
    if not exchanges and not followup:
        return contents
    from google.genai import types

    out: list[Any] = (
        [types.Content(role="user", parts=[types.Part(text=contents)])]
        if isinstance(contents, str)
        else list(contents)
    )
    out.extend(google_tool_contents(exchanges))
    if followup:
        out.append(types.Content(role="user", parts=[types.Part(text=followup)]))
    return out


def read_parts(response: Any) -> tuple[list[str], list[str], list[ToolCallResult]]:
    """Text, thinking and tool calls of a response or stream event."""
    text: list[str] = []
    thinking: list[str] = []
    tool_calls: list[ToolCallResult] = []
    candidate = response.candidates[0] if response.candidates else None
    parts = candidate.content.parts if candidate and candidate.content else None
    for part in parts or []:
        if part.text:
            (thinking if getattr(part, "thought", False) else text).append(part.text)
        call = part.function_call
        if call:
            tool_calls.append(
                ToolCallResult(
                    id=getattr(call, "id", "") or "",
                    name=call.name,
                    arguments=dict(call.args) if call.args else {},
                )
            )
    return text, thinking, tool_calls


def google_usage(raw: Any) -> dict[str, int]:
    """Token usage from ``usage_metadata``."""
    if not raw:
        return {}
    return token_usage(
        getattr(raw, "prompt_token_count", 0),
        getattr(raw, "candidates_token_count", 0),
        getattr(raw, "total_token_count", 0) or 0,
        cache_read_tokens=getattr(raw, "cached_content_token_count", 0),
    )


class GoogleLLMKit(RequestAdapter):
    """Adapter for the Google Gemini API via ``google-genai``.

    Parameters
    ----------
    model:
        Model name (e.g. ``"gemini-2.0-flash"``, ``"gemini-2.5-pro"``).
    api_key:
        Gemini API key.  Falls back to ``GEMINI_API_KEY`` env var.
    """

    provider: str = "google"

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, api_key=api_key, **kwargs)

    # ------------------------------------------------------------------
    # Client helper
    # ------------------------------------------------------------------

    def _make_client(self, *, async_: bool = False) -> Any:
        """One ``genai.Client`` serves sync and async (``client.aio``) calls."""
        from ractogateway.adapters._client_cache import request_timeout

        genai = _require_genai()
        key = self.api_key or os.environ.get("GEMINI_API_KEY")
        timeout = request_timeout()
        if timeout is None:
            return genai.Client(api_key=key)
        return genai.Client(api_key=key, http_options={"timeout": int(timeout * 1000)})

    # ------------------------------------------------------------------
    # Tool translation
    # ------------------------------------------------------------------

    def translate_tools(self, registry: ToolRegistry) -> list[dict[str, Any]]:
        """Convert registry schemas to Gemini function declarations."""
        declarations: list[dict[str, Any]] = []
        for schema in registry.schemas:
            properties: dict[str, Any] = {}
            required: list[str] = []

            for p in schema.parameters:
                prop: dict[str, Any] = {"type": p.type.upper()}
                if p.description:
                    prop["description"] = p.description
                if p.enum is not None:
                    prop["enum"] = p.enum
                if p.type == "array":
                    items = (p.json_schema or {}).get("items") or {}
                    item_type = items.get("type") if isinstance(items, dict) else None
                    prop["items"] = {
                        "type": item_type.upper() if isinstance(item_type, str) else "STRING"
                    }
                properties[p.name] = prop
                if p.required:
                    required.append(p.name)

            decl: dict[str, Any] = {
                "name": schema.name,
                "description": schema.description,
                "parameters": {
                    "type": "OBJECT",
                    "properties": properties,
                },
            }
            if required:
                decl["parameters"]["required"] = required
            declarations.append(decl)

        return declarations

    # ------------------------------------------------------------------
    # Response normalisation
    # ------------------------------------------------------------------

    def _shared_client(self, *, async_: bool = False) -> Any:
        return super()._shared_client()

    def _send(self, client: Any, request: dict[str, Any]) -> Any:
        return client.models.generate_content(**request)

    async def _asend(self, client: Any, request: dict[str, Any]) -> Any:
        return await client.aio.models.generate_content(**request)

    def _normalise(self, response: Any) -> LLMResponse:
        text, thinking, tool_calls = read_parts(response)
        return self._build_response(
            content="\n".join(text) if text else None,
            thinking="\n".join(thinking) if thinking else None,
            tool_calls=tool_calls,
            finish_reason=FinishReason.TOOL_CALL if tool_calls else FinishReason.STOP,
            usage=google_usage(getattr(response, "usage_metadata", None)),
            raw=response,
        )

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
        """Gemini takes contents and a ``GenerateContentConfig``, not a message list."""
        from google.genai import types

        attachments = list(kwargs.pop("attachments", None) or [])
        exchanges, followup = pop_tool_kwargs(kwargs)
        config = self._build_config(
            tools=tools, temperature=temperature, max_tokens=max_tokens, **kwargs
        )
        contents = build_google_contents(history, user_message, attachments=attachments)
        return {
            "model": self.model,
            "contents": _with_tool_turns(contents, exchanges, followup),
            "config": types.GenerateContentConfig(system_instruction=prompt.compile(), **config),
        }

    # ------------------------------------------------------------------
    # Config building
    # ------------------------------------------------------------------

    def _build_config(
        self,
        *,
        tools: ToolRegistry | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> dict[str, Any]:
        native_thinking = bool(kwargs.pop("native_thinking", False))
        thinking_budget = int(kwargs.pop("thinking_budget", 10000))
        effort = kwargs.pop("reasoning_effort", None)
        config: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        thinking_cfg: dict[str, Any] = {}
        if gemini_uses_thinking_level(self.model):
            # Gemini 3+: thinking_level. Sending thinking_budget too is a 400.
            level = gemini_thinking_level(effort)
            if level is not None:
                thinking_cfg["thinking_level"] = level
        elif native_thinking:
            thinking_cfg["thinking_budget"] = thinking_budget
        if native_thinking:
            # Without include_thoughts Gemini never returns thought parts.
            thinking_cfg["include_thoughts"] = True
        if thinking_cfg:
            try:
                from google.genai import types as _gt

                config["thinking_config"] = _gt.ThinkingConfig(**thinking_cfg)
            except (AttributeError, ImportError, TypeError):
                config["thinking_config"] = thinking_cfg
        if tools and len(tools) > 0:
            # GenerateContentConfig.tools takes Tool objects; function
            # declarations go inside one (bare declarations fail validation).
            config["tools"] = [{"function_declarations": self.translate_tools(tools)}]
        config.update(kwargs)
        return config
