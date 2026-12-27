"""Amazon Bedrock adapter — built on the Bedrock Runtime **Converse API**.

Converse gives one request/response shape for every chat model family on
Bedrock (Amazon Nova, Anthropic Claude, Meta Llama, Mistral, Cohere Command,
DeepSeek, AI21, Qwen, OpenAI gpt-oss, ...), including tool use, vision,
documents, guardrails, prompt caching and reasoning output.

Requires ``pip install ractogateway[bedrock]`` (``boto3``).

Notes
-----
* Credentials follow the standard AWS chain (env vars, ``~/.aws``, SSO,
  instance/role credentials). Bedrock API keys work via the
  ``AWS_BEARER_TOKEN_BEDROCK`` environment variable with recent boto3.
* ``model`` may be a base model ID (``amazon.nova-pro-v1:0``), a cross-region
  inference profile (``us.anthropic.claude-sonnet-4-5-20250929-v1:0``,
  ``global.…``) or a full ARN (provisioned throughput, custom models,
  application inference profiles, prompt-management prompts).
* For the newest Claude models, which Anthropic serves through Bedrock's
  Messages-API endpoint, you can instead use
  ``AnthropicDeveloperKit(platform="bedrock")``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, NoReturn

from ractogateway._model_caps import anthropic_caps, anthropic_thinking_param, parse_claude_version
from ractogateway.adapters._request import RequestAdapter
from ractogateway.adapters._tool_messages import bedrock_tool_messages, pop_tool_kwargs
from ractogateway.adapters.base import (
    ChatTurn,
    FinishReason,
    LLMResponse,
    ToolCallResult,
)
from ractogateway.exceptions import (
    RactoGatewayAPIError,
    RactoGatewayAuthError,
    RactoGatewayError,
    RactoGatewayRateLimitError,
    RactoGatewayTimeoutError,
)
from ractogateway.prompts.engine import RactoFile, RactoPrompt
from ractogateway.tools.registry import ToolRegistry

DEFAULT_BEDROCK_MODEL = "amazon.nova-pro-v1:0"


def _require_boto3() -> Any:
    try:
        import boto3
    except ImportError as exc:
        raise ImportError(
            "The 'boto3' package is required for the Amazon Bedrock kit. "
            "Install it with:  pip install ractogateway[bedrock]"
        ) from exc
    return boto3


# ---------------------------------------------------------------------------
# Error mapping
# ---------------------------------------------------------------------------

_BEDROCK_AUTH_CODES = frozenset(
    {
        "AccessDeniedException",
        "UnrecognizedClientException",
        "ExpiredTokenException",
        "InvalidSignatureException",
        "UnauthorizedException",
        "MissingAuthenticationTokenException",
    }
)
_BEDROCK_TIMEOUT_CODES = frozenset({"ModelTimeoutException", "RequestTimeout"})
_BEDROCK_STATUS_BY_CODE: dict[str, int] = {
    "ThrottlingException": 429,
    "ServiceQuotaExceededException": 429,
    "ValidationException": 400,
    "ResourceNotFoundException": 404,
    "ModelNotReadyException": 503,
    "ServiceUnavailableException": 503,
    "InternalServerException": 500,
    "ModelErrorException": 424,
    "ModelStreamErrorException": 424,
}


def wrap_bedrock_error(exc: Exception) -> Exception:
    """Translate botocore / Bedrock exceptions into RactoGateway errors."""
    if isinstance(exc, RactoGatewayError) or type(exc).__module__ == "builtins":
        return exc
    type_name = type(exc).__name__
    response = getattr(exc, "response", None)
    code = ""
    status: int | None = None
    if isinstance(response, dict):
        code = str(response.get("Error", {}).get("Code", ""))
        raw_status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        status = raw_status if isinstance(raw_status, int) else None
    code = code or type_name
    message = f"[bedrock] {code}: {exc}"
    if code in _BEDROCK_AUTH_CODES or type_name in (
        "NoCredentialsError",
        "PartialCredentialsError",
        "NoAuthTokenError",
        "TokenRetrievalError",
    ):
        return RactoGatewayAuthError(message)
    if code in _BEDROCK_TIMEOUT_CODES or "Timeout" in type_name:
        return RactoGatewayTimeoutError(message)
    final_status = status or _BEDROCK_STATUS_BY_CODE.get(code)
    if final_status == 429:  # noqa: PLR2004
        return RactoGatewayRateLimitError(message, status_code=429)
    return RactoGatewayAPIError(message, status_code=final_status)


def raise_bedrock_error(exc: Exception) -> NoReturn:
    """Re-raise *exc* as a RactoGateway error (unchanged if it already is one)."""
    wrapped = wrap_bedrock_error(exc)
    if wrapped is exc:
        raise exc
    raise wrapped from exc


@contextlib.contextmanager
def bedrock_errors() -> Iterator[None]:
    """The Bedrock SDK boundary: botocore errors leave as RactoGateway errors."""
    try:
        yield
    except RactoGatewayError:
        raise
    except Exception as exc:  # noqa: BLE001 - AWS SDK boundary: classified, never swallowed
        raise_bedrock_error(exc)


def _original(exc: BaseException) -> Exception:
    """The botocore exception behind a translated error (for message inspection)."""
    cause = exc.__cause__
    return cause if isinstance(cause, Exception) else exc  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Attachment → Converse content-block conversion
# ---------------------------------------------------------------------------

_IMAGE_FORMATS = {
    "image/jpeg": "jpeg",
    "image/png": "png",
    "image/gif": "gif",
    "image/webp": "webp",
}
_DOCUMENT_FORMATS = {
    "application/pdf": "pdf",
    "text/csv": "csv",
    "application/msword": "doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.ms-excel": "xls",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "text/html": "html",
    "text/plain": "txt",
    "text/markdown": "md",
}
_VIDEO_FORMATS = {
    "video/mp4": "mp4",
    "video/quicktime": "mov",
    "video/x-matroska": "mkv",
    "video/webm": "webm",
    "video/x-flv": "flv",
    "video/mpeg": "mpeg",
    "video/x-ms-wmv": "wmv",
    "video/3gpp": "three_gp",
}
_DOC_NAME_BAD_CHARS = re.compile(r"[^A-Za-z0-9\s\-\(\)\[\]]")


def _document_name(raw: str, index: int, used: set[str]) -> str:
    """Bedrock document names: alnum, single spaces, hyphens, () and []; unique."""
    stem = raw.rsplit(".", 1)[0] if "." in raw else raw
    name = _DOC_NAME_BAD_CHARS.sub("-", stem)
    name = re.sub(r"\s+", " ", name).strip(" -") or f"document-{index + 1}"
    name = name[:200]
    candidate, n = name, 2
    while candidate in used:
        candidate = f"{name}-{n}"
        n += 1
    used.add(candidate)
    return candidate


def build_bedrock_content(user_message: str, attachments: list[RactoFile]) -> list[dict[str, Any]]:
    """Return Converse ``content`` blocks for a user turn (files first, text last)."""
    blocks: list[dict[str, Any]] = []
    used_names: set[str] = set()
    for i, f in enumerate(attachments):
        mime = f.mime_type.lower()
        if mime in _IMAGE_FORMATS:
            blocks.append({"image": {"format": _IMAGE_FORMATS[mime], "source": {"bytes": f.data}}})
        elif mime in _DOCUMENT_FORMATS:
            blocks.append(
                {
                    "document": {
                        "format": _DOCUMENT_FORMATS[mime],
                        "name": _document_name(f.name or "document", i, used_names),
                        "source": {"bytes": f.data},
                    }
                }
            )
        elif mime in _VIDEO_FORMATS:
            blocks.append({"video": {"format": _VIDEO_FORMATS[mime], "source": {"bytes": f.data}}})
        elif f.is_text:
            text = f.data.decode("utf-8", errors="replace")
            if text.strip():
                blocks.append({"text": text})
        else:
            raise ValueError(
                f"Attachment {f.name or '<unnamed>'!r} has MIME type {f.mime_type!r}, which the "
                "Bedrock Converse API cannot accept. Supported: images (jpeg/png/gif/webp), "
                "documents (pdf/csv/doc/docx/xls/xlsx/html/txt/md) and videos (Nova models)."
            )
    blocks.append({"text": user_message})
    return blocks


# ---------------------------------------------------------------------------
# History sanitising — Converse is strict about turn order
# ---------------------------------------------------------------------------


def build_bedrock_messages(
    history: list[ChatTurn] | None,
    user_content: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Return ``(messages, extra_system_texts)``.

    Converse rejects: a first message that is not ``user``; blank text
    blocks; and ``system`` roles in ``messages``. This function:

    * moves ``system`` turns into the system prompt,
    * drops blank turns,
    * merges consecutive same-role turns,
    * prepends a neutral user turn when history starts with ``assistant``,
    * merges the current user turn into a trailing user history turn.
    """
    extra_system: list[str] = []
    messages: list[dict[str, Any]] = []
    for turn in history or []:
        role = turn["role"]
        text = (turn.get("content") or "").strip()
        if not text:
            continue
        if role == "system":
            extra_system.append(text)
            continue
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].append({"text": text})
        else:
            messages.append({"role": role, "content": [{"text": text}]})
    if messages and messages[0]["role"] != "user":
        messages.insert(0, {"role": "user", "content": [{"text": "(conversation continues)"}]})
    if messages and messages[-1]["role"] == "user":
        messages[-1]["content"].extend(user_content)
    else:
        messages.append({"role": "user", "content": list(user_content)})
    return messages, extra_system


# ---------------------------------------------------------------------------
# Streaming state
# ---------------------------------------------------------------------------


@dataclass
class BedrockStreamState:
    """Mutable accumulator for one ``converse_stream`` call."""

    text: str = ""
    thinking: str = ""
    tool_calls: dict[int, dict[str, Any]] = field(default_factory=dict)
    finish_reason: FinishReason = FinishReason.STOP
    usage: dict[str, int] = field(default_factory=dict)
    final_emitted: bool = False


_STREAM_ERROR_KEYS = (
    "internalServerException",
    "modelStreamErrorException",
    "validationException",
    "throttlingException",
    "serviceUnavailableException",
)


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class BedrockLLMKit(RequestAdapter):
    """Adapter for the Amazon Bedrock Converse API.

    Parameters
    ----------
    model:
        Bedrock model ID, inference profile ID or ARN.
    region_name:
        AWS region (falls back to ``AWS_REGION`` / ``AWS_DEFAULT_REGION`` /
        your AWS config).
    aws_access_key_id, aws_secret_access_key, aws_session_token, profile_name:
        Optional explicit credentials / named profile. Omit to use the
        default AWS credential chain.
    endpoint_url:
        Custom endpoint (VPC endpoints, FIPS, LocalStack).
    client:
        A pre-built ``bedrock-runtime`` client (takes precedence over all
        credential parameters — useful for tests and custom sessions).
    guardrail_config:
        Default Bedrock Guardrails config, e.g.
        ``{"guardrailIdentifier": "gr-123", "guardrailVersion": "1"}``.
    boto_config:
        Optional ``botocore.config.Config`` (timeouts, retries, pool size).
    """

    provider: str = "bedrock"

    def __init__(
        self,
        model: str = DEFAULT_BEDROCK_MODEL,
        *,
        region_name: str | None = None,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        aws_session_token: str | None = None,
        profile_name: str | None = None,
        endpoint_url: str | None = None,
        client: Any = None,
        guardrail_config: dict[str, Any] | None = None,
        boto_config: Any = None,
        **kwargs: Any,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("A non-empty Bedrock model ID is required.")
        if (aws_access_key_id is None) != (aws_secret_access_key is None):
            raise ValueError(
                "aws_access_key_id and aws_secret_access_key must be provided together."
            )
        super().__init__(model.strip(), api_key=None, **kwargs)
        self.region_name = region_name
        self.endpoint_url = endpoint_url
        self.guardrail_config = guardrail_config
        self._credentials = {
            "aws_access_key_id": aws_access_key_id,
            "aws_secret_access_key": aws_secret_access_key,
            "aws_session_token": aws_session_token,
            "profile_name": profile_name,
        }
        self._boto_config = boto_config
        self._client = client
        self._client_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Client (boto3 clients are thread-safe: build once, reuse)
    # ------------------------------------------------------------------

    def _boto_client(self, service: str, *, endpoint: bool = True) -> Any:
        boto3 = _require_boto3()
        session_kw = {k: v for k, v in self._credentials.items() if v is not None}
        session = boto3.Session(**session_kw)
        client_kw: dict[str, Any] = {}
        if self.region_name:
            client_kw["region_name"] = self.region_name
        if endpoint and self.endpoint_url:
            client_kw["endpoint_url"] = self.endpoint_url
        if self._boto_config is not None:
            client_kw["config"] = self._boto_config
        return session.client(service, **client_kw)

    def _make_client(self, *, async_: bool = False) -> Any:  # boto3 has no async client
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is None:
                self._client = self._boto_client("bedrock-runtime")
        return self._client

    def make_control_client(self) -> Any:
        """A ``bedrock`` control-plane client (model / inference-profile listing)."""
        return self._boto_client("bedrock", endpoint=False)

    # ------------------------------------------------------------------
    # Model family helpers
    # ------------------------------------------------------------------

    @property
    def is_claude(self) -> bool:
        return parse_claude_version(self.model) is not None

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def translate_tools(self, registry: ToolRegistry) -> list[dict[str, Any]]:
        """Convert registry schemas to Converse ``toolSpec`` entries."""
        return [
            {
                "toolSpec": {
                    "name": schema.name,
                    # Converse requires a non-empty description.
                    "description": schema.description or schema.name,
                    "inputSchema": {"json": schema.to_json_schema()},
                }
            }
            for schema in registry.schemas
        ]

    # ------------------------------------------------------------------
    # Request building
    # ------------------------------------------------------------------

    @staticmethod
    def _messages(
        history: list[ChatTurn] | None,
        user_content: list[dict[str, Any]],
        exchanges: Any,
        followup: str | None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Conversation messages, and system texts found in the history."""
        messages, extra_system = build_bedrock_messages(history, user_content)
        messages = [*messages, *bedrock_tool_messages(exchanges)]
        if followup:
            last = messages[-1]
            if last.get("role") == "user":
                messages[-1] = {**last, "content": [*last["content"], {"text": followup}]}
            else:
                messages.append({"role": "user", "content": [{"text": followup}]})
        return messages, extra_system

    def _inference(
        self,
        extra_fields: dict[str, Any],
        *,
        temperature: float,
        max_tokens: int,
        top_p: float | None,
        top_k: int | None,
        stop: Any,
        native_thinking: bool,
        thinking_budget: int,
    ) -> dict[str, Any]:
        """The ``inferenceConfig``; model-specific settings are added to *extra_fields*."""
        inference: dict[str, Any] = {"maxTokens": max_tokens}
        sampling_ok = True
        if self.is_claude:
            caps = anthropic_caps(self.model)
            sampling_ok = caps.sampling_params
            thinking = anthropic_thinking_param(
                caps,
                native_thinking=native_thinking,
                thinking_budget=thinking_budget,
                max_tokens=max_tokens,
            )
            if thinking is not None:
                extra_fields.setdefault("thinking", thinking)
                if thinking.get("type") == "enabled":
                    temperature = 1.0  # budget thinking requires temperature=1
                    top_p = None
        if top_k is not None and sampling_ok:
            extra_fields.setdefault("top_k", top_k)
        if sampling_ok:
            inference["temperature"] = temperature
            if top_p is not None:
                inference["topP"] = top_p
        if stop:
            inference["stopSequences"] = [stop] if isinstance(stop, str) else list(stop)
        return inference

    def _tool_config(
        self, tools: ToolRegistry, tool_choice: Any, prompt_caching: bool
    ) -> dict[str, Any]:
        specs: list[dict[str, Any]] = self.translate_tools(tools)
        if prompt_caching:
            specs.append({"cachePoint": {"type": "default"}})
        config: dict[str, Any] = {"tools": specs}
        if tool_choice is not None:
            config["toolChoice"] = tool_choice
        return config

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
        kwargs.pop("reasoning_effort", None)  # no portable Converse equivalent
        attachments = list(kwargs.pop("attachments", None) or [])
        prompt_caching = bool(kwargs.pop("prompt_caching", False))
        guardrail = kwargs.pop("guardrail_config", None) or self.guardrail_config
        top_p = kwargs.pop("top_p", None)
        top_k = kwargs.pop("top_k", None)
        stop = kwargs.pop("stop", None) or kwargs.pop("stop_sequences", None)
        extra_fields = dict(kwargs.pop("additional_model_request_fields", None) or {})
        extra_fields.update(kwargs.pop("additionalModelRequestFields", None) or {})

        exchanges, followup = pop_tool_kwargs(kwargs)
        messages, extra_system = self._messages(
            history, build_bedrock_content(user_message, attachments), exchanges, followup
        )
        system: list[dict[str, Any]] = [{"text": prompt.compile()}]
        system.extend({"text": t} for t in extra_system)
        if prompt_caching:
            system.append({"cachePoint": {"type": "default"}})

        inference = self._inference(
            extra_fields,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            top_k=top_k,
            stop=stop,
            native_thinking=native_thinking,
            thinking_budget=thinking_budget,
        )
        request: dict[str, Any] = {
            "modelId": self.model,
            "messages": messages,
            "system": system,
            "inferenceConfig": inference,
        }
        if not supports_system_prompt(self.model):
            request = fold_system_into_messages(request)
        if tools and len(tools) > 0:
            request["toolConfig"] = self._tool_config(
                tools, kwargs.pop("tool_choice", None), prompt_caching
            )
        if extra_fields:
            request["additionalModelRequestFields"] = extra_fields
        if guardrail:
            request["guardrailConfig"] = guardrail
        # Remaining keys are native Converse parameters (requestMetadata,
        # performanceConfig, additionalModelResponseFieldPaths, ...).
        request.update(kwargs)
        return request

    # ------------------------------------------------------------------
    # Response normalisation
    # ------------------------------------------------------------------

    @staticmethod
    def _map_finish_reason(reason: str | None) -> FinishReason:
        mapping: dict[str | None, FinishReason] = {
            "end_turn": FinishReason.STOP,
            "stop_sequence": FinishReason.STOP,
            "tool_use": FinishReason.TOOL_CALL,
            "max_tokens": FinishReason.LENGTH,
            "model_context_window_exceeded": FinishReason.LENGTH,
            "guardrail_intervened": FinishReason.CONTENT_FILTER,
            "content_filtered": FinishReason.CONTENT_FILTER,
        }
        return mapping.get(reason, FinishReason.STOP)

    @staticmethod
    def _map_usage(raw: dict[str, Any] | None) -> dict[str, int]:
        if not raw:
            return {}
        inp = int(raw.get("inputTokens") or 0)
        out = int(raw.get("outputTokens") or 0)
        usage = {
            "prompt_tokens": inp,
            "completion_tokens": out,
            "total_tokens": int(raw.get("totalTokens") or inp + out),
        }
        for src, dst in (
            ("cacheReadInputTokens", "cache_read_tokens"),
            ("cacheWriteInputTokens", "cache_write_tokens"),
        ):
            if raw.get(src):
                usage[dst] = int(raw[src])
        return usage

    def _normalise(self, response: dict[str, Any]) -> LLMResponse:
        message = (response.get("output") or {}).get("message") or {}
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[ToolCallResult] = []
        for block in message.get("content") or []:
            if "text" in block:
                text_parts.append(block["text"])
            elif "toolUse" in block:
                tu = block["toolUse"]
                args = tu.get("input")
                tool_calls.append(
                    ToolCallResult(
                        id=str(tu.get("toolUseId", "")),
                        name=str(tu.get("name", "")),
                        arguments=args if isinstance(args, dict) else {},
                    )
                )
            elif "reasoningContent" in block:
                rt = (block["reasoningContent"] or {}).get("reasoningText") or {}
                if rt.get("text"):
                    thinking_parts.append(rt["text"])
        finish = self._map_finish_reason(response.get("stopReason"))
        if tool_calls and finish is FinishReason.STOP:
            finish = FinishReason.TOOL_CALL
        return self._build_response(
            content="\n".join(text_parts) if text_parts else None,
            thinking="\n".join(thinking_parts) if thinking_parts else None,
            tool_calls=tool_calls,
            finish_reason=finish,
            usage=self._map_usage(response.get("usage")),
            raw=response,
        )

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def _shared_client(self, *, async_: bool = False) -> Any:
        return None  # built on first use, in the worker thread for async calls

    def _send(self, client: Any, request: dict[str, Any]) -> Any:
        return self.converse_with_fallback(request)

    async def _asend(self, client: Any, request: dict[str, Any]) -> Any:
        # boto3 is synchronous: a worker thread keeps the event loop free.
        return await asyncio.to_thread(self.converse_with_fallback, request)

    def converse_with_fallback(self, request: dict[str, Any]) -> dict[str, Any]:
        """Call ``converse``; if the model rejects system prompts, retry folded."""
        client = self._make_client()
        try:
            with bedrock_errors():
                return dict(client.converse(**request))
        except RactoGatewayAPIError as exc:
            if "system" not in request or not _rejects_system_prompt(_original(exc)):
                raise
        with bedrock_errors():
            return dict(client.converse(**fold_system_into_messages(request)))

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def iter_stream_events(self, request: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Yield raw ``converse_stream`` events, mapping errors."""
        try:
            with bedrock_errors():
                response = self._make_client().converse_stream(**request)
        except RactoGatewayAPIError as exc:
            original = _original(exc)
            if "system" in request and _rejects_system_prompt(original):
                yield from self.iter_stream_events(fold_system_into_messages(request))
                return
            if _rejects_streaming(original):
                # Some models cannot stream (e.g. with tools): fall back to a
                # single converse call replayed as stream events.
                yield from synthesize_stream_events(self.converse_with_fallback(request))
                return
            raise
        with bedrock_errors():
            for event in response["stream"]:
                for key in _STREAM_ERROR_KEYS:
                    if key in event:
                        detail = (
                            event[key].get("message", "") if isinstance(event[key], dict) else ""
                        )
                        code = key[0].upper() + key[1:]
                        raise RactoGatewayAPIError(
                            f"[bedrock] {code}: {detail}",
                            status_code=_BEDROCK_STATUS_BY_CODE.get(code),
                        )
                yield event

    async def aiter_stream_events(self, request: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        """Async wrapper: a worker thread drives the blocking event stream."""
        async for item in _aiter_from_thread(lambda: self.iter_stream_events(request)):
            yield item


# ---------------------------------------------------------------------------
# Per-model feature fallbacks
# ---------------------------------------------------------------------------

#: Bedrock chat models whose Converse integration rejects system prompts.
_NO_SYSTEM_PROMPT_RE = re.compile(
    r"(?:amazon\.titan-text|amazon\.titan-tg1|mistral\.mistral-7b|mistral\.mixtral-8x7b|"
    r"cohere\.command-text|cohere\.command-light-text|ai21\.j2)",
    re.IGNORECASE,
)


def supports_system_prompt(model: str) -> bool:
    return _NO_SYSTEM_PROMPT_RE.search(model) is None


def _error_text(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    msg = ""
    if isinstance(response, dict):
        msg = str(response.get("Error", {}).get("Message", ""))
    return f"{msg} {exc}".lower()


def _rejects_system_prompt(exc: Exception) -> bool:
    text = _error_text(exc)
    return "system" in text and ("support" in text or "not allowed" in text)


def _rejects_streaming(exc: Exception) -> bool:
    text = _error_text(exc)
    return "stream" in text and ("support" in text or "not allowed" in text)


def fold_system_into_messages(request: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of *request* with system text prepended to the first user turn."""
    folded = dict(request)
    system = folded.pop("system", None) or []
    texts = [b["text"] for b in system if isinstance(b, dict) and b.get("text")]
    if not texts:
        return folded
    messages = [dict(m) for m in folded.get("messages", [])]
    preamble = {"text": "[Instructions]\n" + "\n\n".join(texts) + "\n[/Instructions]"}
    if messages and messages[0].get("role") == "user":
        messages[0]["content"] = [preamble, *messages[0].get("content", [])]
    else:
        messages.insert(0, {"role": "user", "content": [preamble]})
    folded["messages"] = messages
    return folded


def synthesize_stream_events(response: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Replay a non-streaming Converse response as ``converse_stream`` events."""
    message = (response.get("output") or {}).get("message") or {}
    yield {"messageStart": {"role": message.get("role", "assistant")}}
    for idx, block in enumerate(message.get("content") or []):
        if "reasoningContent" in block:
            text = ((block["reasoningContent"] or {}).get("reasoningText") or {}).get("text")
            if text:
                yield {
                    "contentBlockDelta": {
                        "delta": {"reasoningContent": {"text": text}},
                        "contentBlockIndex": idx,
                    }
                }
        elif "text" in block:
            yield {
                "contentBlockDelta": {"delta": {"text": block["text"]}, "contentBlockIndex": idx}
            }
        elif "toolUse" in block:
            tu = block["toolUse"]
            yield {
                "contentBlockStart": {
                    "start": {
                        "toolUse": {"toolUseId": tu.get("toolUseId"), "name": tu.get("name")}
                    },
                    "contentBlockIndex": idx,
                }
            }
            yield {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": json.dumps(tu.get("input") or {})}},
                    "contentBlockIndex": idx,
                }
            }
        yield {"contentBlockStop": {"contentBlockIndex": idx}}
    yield {"messageStop": {"stopReason": response.get("stopReason", "end_turn")}}
    yield {"metadata": {"usage": response.get("usage") or {}}}


_SENTINEL = object()


async def _aiter_from_thread(
    factory: Callable[[], Iterator[dict[str, Any]]],
) -> AsyncIterator[dict[str, Any]]:
    """Consume a blocking iterator in a thread, yielding items to asyncio.

    Exceptions in the producer are re-raised in the consumer. If the consumer
    stops early (break / cancellation) the producer stops forwarding items and
    exits after its current blocking read. The producer never blocks on the
    event loop, so it cannot deadlock if the loop shuts down first.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    stop = threading.Event()

    def _put(item: Any) -> None:
        if stop.is_set():
            return
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:  # loop already closed
            stop.set()

    def _produce() -> None:
        try:
            for item in factory():
                if stop.is_set():
                    return
                _put(item)
        except BaseException as exc:  # noqa: BLE001 - forwarded to the consumer thread, re-raised there
            _put(exc)
            return
        _put(_SENTINEL)

    loop.run_in_executor(None, _produce)
    try:
        while True:
            item = await queue.get()
            if item is _SENTINEL:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
