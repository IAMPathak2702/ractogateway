"""Pydantic models for MCP server and client configuration.

These models carry no optional-dependency imports: they are safe to import
even without the ``mcp`` package installed.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ractogateway.exceptions import RactoGatewayError


class MCPServerConfig(BaseModel):
    """Configuration for a :class:`~ractogateway.mcp.server.RactoMCPServer` instance.

    Parameters
    ----------
    name:
        Server name shown to MCP clients (e.g. Claude Desktop).
    description:
        Optional human-readable description of the server.
    version:
        Server version string (SemVer recommended).
    """

    name: str = Field(..., description="Server name shown to MCP clients.")
    description: str = Field(default="", description="Optional server description.")
    version: str = Field(default="0.1.0", description="Server version string (SemVer).")

    model_config = {"frozen": True}


class MCPClientConfig(BaseModel):
    """Configuration for connecting to an MCP server.

    Parameters
    ----------
    transport:
        MCP transport to use.  ``"stdio"`` is standard for subprocess-based
        servers (e.g. Claude Desktop). ``"sse"`` / ``"streamable-http"`` are
        for HTTP-based servers.
    command:
        Executable to launch the server process — **required for stdio**.
    args:
        Command-line arguments passed to *command* (stdio only).
    env:
        Extra environment variables injected into the server process
        (stdio only).  Merged on top of the MCP SDK's *safe* default
        environment (``PATH``, home, temp, ...), **not** your full
        environment: API keys and other secrets are never passed to a server
        unless you list them here.
    url:
        Server URL — **required for sse / streamable-http**.
        Examples: ``"http://localhost:8000/sse"`` (sse),
        ``"http://localhost:8000/mcp"`` (streamable-http).
    headers:
        HTTP headers sent with every request (sse / streamable-http only),
        e.g. ``{"Authorization": "Bearer <token>"}``.
    timeout:
        Seconds to wait for each server response, including the connection
        handshake (default 60).  ``None`` waits indefinitely.
    """

    transport: Literal["stdio", "sse", "streamable-http"] = Field(
        ...,
        description="MCP transport protocol.",
    )
    command: str | None = Field(
        default=None,
        description="Server process command (stdio transport only).",
    )
    args: list[str] = Field(
        default_factory=list,
        description="Command arguments (stdio transport only).",
    )
    env: dict[str, str] = Field(
        default_factory=dict,
        description="Extra environment variables (stdio transport only).",
        repr=False,
    )
    url: str | None = Field(
        default=None,
        description="Server URL (sse / streamable-http transport only).",
    )
    headers: dict[str, str] = Field(
        default_factory=dict,
        description="HTTP headers (sse / streamable-http transport only).",
        repr=False,
    )
    timeout: float | None = Field(
        default=60.0,
        gt=0,
        description="Seconds to wait for each server response (None = no limit).",
    )

    model_config = {"frozen": True}


class MCPToolResult(BaseModel):
    """Result returned from calling a remote MCP tool.

    Parameters
    ----------
    content:
        Text content of the tool response.  Multiple content blocks
        are joined with ``"\\n"``; binary blocks (images, audio) appear as a
        short placeholder.
    is_error:
        ``True`` when the tool itself reported an error condition.
    structured_content:
        The tool's structured JSON output, when the server returns one.
    """

    content: str = Field(..., description="Text content of the tool response.")
    is_error: bool = Field(default=False, description="True if the tool reported an error.")
    structured_content: dict[str, Any] | None = Field(
        default=None, description="Structured JSON output, when the server returns one."
    )


class MCPToolError(RactoGatewayError):
    """A remote MCP tool called through a ``ToolRegistry`` reported an error."""
