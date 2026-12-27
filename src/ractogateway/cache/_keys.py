"""Cache keys built from the whole request, not just the last user message.

Two requests may share a cached answer only when everything that can change
the answer matches: the namespace (tenant / user / conversation), model,
system prompt, history, tools, attachments, response model and every
generation parameter.  :func:`request_fingerprint` hashes all of it.

:func:`request_scope` hashes the same payload *without* the user message.  The
semantic cache uses it as a partition key, so similarity search only compares
queries that were asked under identical conditions.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

#: ChatConfig fields that change the provider request or post-processing.
_GENERATION_FIELDS: tuple[str, ...] = (
    "temperature",
    "max_tokens",
    "native_thinking",
    "thinking_budget",
    "reasoning_effort",
    "prompt_caching",
    "auto_execute_tools",
    "max_tool_turns",
    "max_validation_retries",
    "allow_autofill",
)


def _tools_payload(tools: Any) -> list[Any]:
    if tools is None:
        return []
    out: list[Any] = []
    for schema in getattr(tools, "schemas", []) or []:
        try:
            body: Any = schema.to_json_schema()
        except (TypeError, ValueError, AttributeError):  # schema not JSON-serialisable
            body = repr(schema)
        out.append([getattr(schema, "name", ""), getattr(schema, "description", ""), body])
    out.sort(key=lambda item: str(item[0]))
    return out


def _attachments_payload(attachments: Any) -> list[str]:
    hashes: list[str] = []
    for att in attachments or []:
        data = getattr(att, "data", b"")
        if isinstance(data, str):
            data = data.encode()
        digest = hashlib.sha256(bytes(data)).hexdigest()
        hashes.append(f"{getattr(att, 'mime_type', '')}:{digest}")
    return hashes


def _response_model_payload(response_model: Any) -> Any:
    if response_model is None:
        return None
    try:
        return response_model.model_json_schema()
    except (TypeError, ValueError, AttributeError):  # PydanticUserError is a TypeError
        return f"{response_model.__module__}.{response_model.__qualname__}"


def _payload(config: Any, *, system_prompt: str, model: str) -> dict[str, Any]:
    history = [
        [getattr(m.role, "value", str(m.role)), m.content] for m in getattr(config, "history", [])
    ]
    return {
        "v": 2,
        "ns": getattr(config, "cache_namespace", None),
        "model": model,
        "system": system_prompt,
        "history": history,
        "tools": _tools_payload(getattr(config, "tools", None)),
        "attachments": _attachments_payload(getattr(config, "attachments", None)),
        "response_model": _response_model_payload(getattr(config, "response_model", None)),
        "gen": {k: getattr(config, k, None) for k in _GENERATION_FIELDS},
        "extra": getattr(config, "extra", {}) or {},
    }


def _digest(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def request_fingerprint(config: Any, *, system_prompt: str, model: str) -> str:
    """SHA-256 over the full request (namespace, history, tools, params, message)."""
    payload = _payload(config, system_prompt=system_prompt, model=model)
    payload["user"] = config.user_message
    return _digest(payload)


def request_scope(config: Any, *, system_prompt: str, model: str) -> str:
    """SHA-256 over the full request *except* the user message."""
    return _digest(_payload(config, system_prompt=system_prompt, model=model))


__all__ = ["request_fingerprint", "request_scope"]
