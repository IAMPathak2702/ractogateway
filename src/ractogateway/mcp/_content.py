"""MCP resources and prompts: URI templates, message shapes and request handlers."""

from __future__ import annotations

import base64
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote

from ractogateway._models.chat import Message
from ractogateway.mcp._compat import protocol_error
from ractogateway.mcp._runtime import HandlerError, ServerRuntime, result_text
from ractogateway.tools.registry import ToolRegistry

_RESOURCE_NOT_FOUND = -32002
_INVALID_PARAMS = -32602
_INTERNAL_ERROR = -32603


# ---------------------------------------------------------------------------
# Resources and prompts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Resource:
    uri: str
    name: str
    description: str
    mime_type: str
    pattern: re.Pattern[str] | None  # None: a fixed URI, not a template

    def match(self, uri: str) -> dict[str, str] | None:
        """Template arguments for *uri*, or ``None`` when it does not match."""
        if self.pattern is None:
            return {} if uri == self.uri else None
        found = self.pattern.fullmatch(uri)
        if found is None:
            return None
        values = {k: unquote(v) for k, v in found.groupdict().items()}
        # An encoded "../" must not reach code that builds paths from the value.
        if any("/" in v or "\\" in v or v in (".", "..") for v in values.values()):
            return None
        return values


def uri_pattern(uri: str) -> re.Pattern[str] | None:
    """Regex for a URI template such as ``users://{user_id}/profile``."""
    parts = re.split(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", uri)
    if len(parts) == 1:
        return None
    return re.compile(
        "".join(
            f"(?P<{part}>[^/?#]+)" if index % 2 else re.escape(part)
            for index, part in enumerate(parts)
        )
    )


def _prompt_messages(value: Any) -> list[tuple[str, str]]:
    """Normalise a prompt function's return value to ``(role, text)`` pairs."""
    items = value if isinstance(value, (list, tuple)) else [value]
    messages: list[tuple[str, str]] = []
    for item in items:
        if isinstance(item, Mapping):
            messages.append((str(item.get("role", "user")), result_text(item.get("content", ""))))
        elif isinstance(item, Message):
            messages.append((item.role.value, item.content))
        else:
            messages.append(("user", result_text(item)))
    return messages


def content_handlers(
    runtime: ServerRuntime,
    mcp_types: Any,
    resources: list[Resource],
    resource_registry: ToolRegistry,
    prompts: ToolRegistry,
) -> dict[str, Any]:
    """``{method: async handler(raw_context, params)}`` for resources and prompts."""

    async def _run(raw: Any, registry: ToolRegistry, name: str, args: dict[str, Any]) -> Any:
        try:
            ctx = runtime.context(raw)
            runtime.check_rate(ctx)
            return await runtime.invoke(ctx, registry, name, args)
        except HandlerError as exc:
            raise protocol_error(_INTERNAL_ERROR, str(exc)) from exc

    async def _list_resources(_raw: Any, _params: Any) -> Any:
        return mcp_types.ListResourcesResult(
            resources=[
                mcp_types.Resource(
                    uri=r.uri, name=r.name, description=r.description, mimeType=r.mime_type
                )
                for r in resources
                if r.pattern is None
            ]
        )

    async def _list_templates(_raw: Any, _params: Any) -> Any:
        return mcp_types.ListResourceTemplatesResult(
            resourceTemplates=[
                mcp_types.ResourceTemplate(
                    uriTemplate=r.uri,
                    name=r.name,
                    description=r.description,
                    mimeType=r.mime_type,
                )
                for r in resources
                if r.pattern is not None
            ]
        )

    async def _read_resource(raw: Any, params: Any) -> Any:
        uri = str(params.uri)
        for r in resources:
            args = r.match(uri)
            if args is None:
                continue
            value = await _run(raw, resource_registry, r.uri, args)
            if isinstance(value, bytes):
                content = mcp_types.BlobResourceContents(
                    uri=params.uri,
                    mimeType=r.mime_type,
                    blob=base64.b64encode(value).decode("ascii"),
                )
            else:
                content = mcp_types.TextResourceContents(
                    uri=params.uri, mimeType=r.mime_type, text=result_text(value)
                )
            return mcp_types.ReadResourceResult(contents=[content])
        raise protocol_error(_RESOURCE_NOT_FOUND, f"Resource not found: {uri}")

    async def _list_prompts(_raw: Any, _params: Any) -> Any:
        return mcp_types.ListPromptsResult(
            prompts=[
                mcp_types.Prompt(
                    name=s.name,
                    description=s.description,
                    arguments=[
                        mcp_types.PromptArgument(
                            name=p.name,
                            description=p.description or None,
                            required=p.required,
                        )
                        for p in s.parameters
                    ],
                )
                for s in prompts.schemas
            ]
        )

    async def _get_prompt(raw: Any, params: Any) -> Any:
        schema = prompts.get_schema(params.name)
        if schema is None:
            raise protocol_error(_INVALID_PARAMS, f"Unknown prompt: {params.name}")
        value = await _run(raw, prompts, params.name, dict(params.arguments or {}))
        return mcp_types.GetPromptResult(
            description=schema.description,
            messages=[
                mcp_types.PromptMessage(
                    role="assistant" if role == "assistant" else "user",
                    content=mcp_types.TextContent(type="text", text=text),
                )
                for role, text in _prompt_messages(value)
            ],
        )

    handlers: dict[str, Any] = {}
    if resources:
        handlers["list_resources"] = _list_resources
        handlers["list_resource_templates"] = _list_templates
        handlers["read_resource"] = _read_resource
    if len(prompts):
        handlers["list_prompts"] = _list_prompts
        handlers["get_prompt"] = _get_prompt
    return handlers
