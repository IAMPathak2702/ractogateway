"""Translate between OpenAI Chat Completions JSON and RactoGateway models.

Pure functions with no web-framework imports, so they are easy to test.
"""

from __future__ import annotations

import base64
import binascii
import json
import time
import uuid
from typing import Any

from ractogateway._models.chat import ChatConfig, Message, MessageRole
from ractogateway._models.stream import StreamChunk
from ractogateway.adapters.base import FinishReason, LLMResponse
from ractogateway.prompts.engine import RactoFile, RactoPrompt


class RequestError(ValueError):
    """The client's request cannot be served (mapped to HTTP 400)."""

    def __init__(self, message: str, *, param: str | None = None) -> None:
        super().__init__(message)
        self.param = param


_FINISH_MAP: dict[FinishReason, str] = {
    FinishReason.STOP: "stop",
    FinishReason.LENGTH: "length",
    FinishReason.TOOL_CALL: "tool_calls",
    FinishReason.CONTENT_FILTER: "content_filter",
    FinishReason.ERROR: "stop",
}


def _text_and_files(content: Any, index: int) -> tuple[str, list[RactoFile]]:
    """Flatten an OpenAI message ``content`` (string or parts list)."""
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        raise RequestError("message content must be a string or a list of parts", param="messages")
    texts: list[str] = []
    files: list[RactoFile] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "text":
            texts.append(str(part.get("text", "")))
        elif kind == "image_url":
            url = (part.get("image_url") or {}).get("url", "")
            files.append(_data_url_file(str(url), index))
    return "\n".join(t for t in texts if t), files


def _data_url_file(url: str, index: int) -> RactoFile:
    # Remote URLs are refused on purpose: fetching them would let clients
    # make the gateway request arbitrary addresses (SSRF).
    if not url.startswith("data:") or ";base64," not in url:
        raise RequestError(
            "only base64 data: URLs are accepted for images "
            "(data:image/png;base64,...); remote image URLs are not fetched",
            param=f"messages[{index}].content",
        )
    header, b64 = url.split(",", 1)
    mime = header[5:].split(";", 1)[0] or "application/octet-stream"
    try:
        data = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise RequestError("invalid base64 image data", param="messages") from exc
    return RactoFile.from_bytes(data, mime)


def raw_system_prompt(system_text: str, *, json_mode: bool, schema: Any = None) -> RactoPrompt:
    """Wrap a client's plain system message in a minimal :class:`RactoPrompt`."""
    constraints = ["Follow the instructions in this system message."]
    if json_mode:
        constraints.append("Reply with a single valid JSON value and nothing else.")
    if schema is not None:
        constraints.append("The JSON must match this JSON Schema: " + json.dumps(schema))
    return RactoPrompt(
        role="You are a helpful assistant.",
        aim=system_text.strip() or "Respond helpfully to the user's latest message.",
        constraints=constraints,
        tone="Match the style the conversation calls for.",
        output_format="json" if json_mode else "text",
        anti_hallucination=False,
    )


def _split_messages(
    messages: list[Any],
) -> tuple[list[str], list[tuple[MessageRole, str, list[RactoFile]]]]:
    """System texts, and the user / assistant turns."""
    system_parts: list[str] = []
    turns: list[tuple[MessageRole, str, list[RactoFile]]] = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise RequestError("each message must be an object", param=f"messages[{i}]")
        role = msg.get("role")
        text, files = _text_and_files(msg.get("content"), i)
        if role in ("system", "developer"):
            system_parts.append(text)
        elif role == "user":
            turns.append((MessageRole.USER, text, files))
        elif role == "assistant":
            turns.append((MessageRole.ASSISTANT, text, []))
        else:
            raise RequestError(f"unsupported message role {role!r}", param=f"messages[{i}]")
    return system_parts, turns


def _system_prompt(system_parts: list[str], fmt: Any) -> RactoPrompt:
    """System prompt for *system_parts* and the request's ``response_format``."""
    fmt = fmt if isinstance(fmt, dict) else {}
    fmt_type = fmt.get("type")
    schema = (fmt.get("json_schema") or {}).get("schema") if fmt_type == "json_schema" else None
    return raw_system_prompt(
        "\n\n".join(p for p in system_parts if p),
        json_mode=fmt_type in ("json_object", "json_schema"),
        schema=schema,
    )


def to_chat_config(body: dict[str, Any], *, prompt_caching: bool = False) -> ChatConfig:
    """Build a :class:`ChatConfig` from an OpenAI ``/v1/chat/completions`` body."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("'messages' must be a non-empty list", param="messages")
    if body.get("tools") or body.get("functions"):
        raise RequestError(
            "tool calling is not supported through the gateway proxy yet; "
            "call the Python kits directly for tools",
            param="tools",
        )
    if body.get("n", 1) not in (1, None):
        raise RequestError("only n=1 is supported", param="n")

    system_parts, turns = _split_messages(messages)
    if not turns or turns[-1][0] is not MessageRole.USER:
        raise RequestError("the last message must come from the user", param="messages")
    _, user_text, attachments = turns[-1]
    if not user_text.strip() and not attachments:
        raise RequestError("the last user message is empty", param="messages")
    history = [Message(role=role, content=text) for role, text, _ in turns[:-1] if text]

    max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or 4096
    temperature = body.get("temperature")
    fields: dict[str, Any] = {
        "user_message": user_text or "(see attached files)",
        "prompt": _system_prompt(system_parts, body.get("response_format")),
        "history": history,
        "max_tokens": int(max_tokens),
        "attachments": attachments or None,
        "prompt_caching": prompt_caching,
    }
    if temperature is not None:
        fields["temperature"] = float(temperature)
    if body.get("reasoning_effort"):
        fields["reasoning_effort"] = body["reasoning_effort"]
    try:
        return ChatConfig(**fields)
    except ValueError as exc:
        raise RequestError(str(exc)) from exc


def _openai_usage(usage: dict[str, int]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "total_tokens": int(usage.get("total_tokens", 0))
        or int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)),
    }
    if usage.get("cache_read_tokens"):
        out["prompt_tokens_details"] = {"cached_tokens": int(usage["cache_read_tokens"])}
    if usage.get("reasoning_tokens"):
        out["completion_tokens_details"] = {"reasoning_tokens": int(usage["reasoning_tokens"])}
    return out


def new_completion_id() -> str:
    """An OpenAI-style completion id."""
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def to_completion(response: LLMResponse, requested_model: str) -> dict[str, Any]:
    """Render an :class:`LLMResponse` as an OpenAI ``chat.completion`` object."""
    return {
        "id": new_completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": response.model or requested_model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": response.content or ""},
                "finish_reason": _FINISH_MAP.get(response.finish_reason, "stop"),
            }
        ],
        "usage": _openai_usage(response.usage),
        "ractogateway": {"cost_usd": response.cost_usd, "thinking": response.thinking},
    }


def chunk_payload(
    completion_id: str,
    model: str,
    created: int,
    *,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One OpenAI ``chat.completion.chunk`` object."""
    payload: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        payload["choices"] = []
        payload["usage"] = usage
    return payload


def stream_finish(chunk: StreamChunk) -> tuple[str, dict[str, Any]]:
    """Finish reason and OpenAI usage for the final stream chunk."""
    reason = _FINISH_MAP.get(chunk.finish_reason or FinishReason.STOP, "stop")
    return reason, _openai_usage(chunk.usage)


def to_embedding_list(
    vectors: list[list[float]], model: str, usage: dict[str, int]
) -> dict[str, Any]:
    """Render embeddings as an OpenAI ``list`` of ``embedding`` objects."""
    prompt_tokens = int(usage.get("prompt_tokens", usage.get("total_tokens", 0)))
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": i, "embedding": vec} for i, vec in enumerate(vectors)
        ],
        "model": model,
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
    }
