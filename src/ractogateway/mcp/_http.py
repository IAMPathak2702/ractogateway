"""HTTP side of the MCP server: the ASGI apps and the guard in front of them."""

from __future__ import annotations

import contextlib
import hmac
import inspect
import ipaddress
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any, Literal

from ractogateway.mcp._runtime import USER_SCOPE_KEY, MCPServerSettings

#: Verifies a bearer token; returns the user id, or ``None`` to reject it.
TokenVerifier = Callable[[str], "str | Awaitable[str | None] | None"]

HTTPTransport = Literal["sse", "streamable-http"]

# ---------------------------------------------------------------------------
# HTTP apps
# ---------------------------------------------------------------------------


def sse_app(mcp_server: Any) -> Any:
    """Starlette app for the SSE transport (``/sse`` + ``/messages/``)."""
    from mcp.server.sse import SseServerTransport
    from starlette.applications import Starlette
    from starlette.responses import Response
    from starlette.routing import Mount, Route

    sse = SseServerTransport("/messages/")

    async def _handle_sse(request: Any) -> Any:
        async with sse.connect_sse(request.scope, request.receive, request._send) as streams:
            await mcp_server.run(
                streams[0], streams[1], mcp_server.create_initialization_options()
            )
        # Starlette calls the return value; None would raise on every disconnect.
        return Response()

    return Starlette(
        routes=[
            Route("/sse", endpoint=_handle_sse),
            Mount("/messages/", app=sse.handle_post_message),
        ]
    )


def streamable_http_app(mcp_server: Any, settings: MCPServerSettings) -> Any:
    """Starlette app for the streamable-HTTP transport (``/mcp``)."""
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from starlette.applications import Starlette
    from starlette.routing import Route

    # A new manager per lifespan: the SDK's cannot be started twice.
    current: list[Any] = []

    class _Endpoint:  # a class instance, so Starlette treats it as a raw ASGI app
        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            if not current:
                raise RuntimeError(
                    "The MCP session manager is not running. Run this app's lifespan "
                    "(see RactoMCPServer.get_asgi_app)."
                )
            await current[0].handle_request(scope, receive, send)

    @contextlib.asynccontextmanager
    async def _lifespan(_app: Any) -> AsyncIterator[None]:
        manager = StreamableHTTPSessionManager(
            mcp_server,
            stateless=settings.stateless,
            session_idle_timeout=None if settings.stateless else settings.session_ttl,
            max_sessions=settings.max_sessions,
        )
        async with manager.run():
            current.append(manager)
            try:
                yield
            finally:
                current.clear()

    return Starlette(routes=[Route("/mcp", endpoint=_Endpoint())], lifespan=_lifespan)


# ---------------------------------------------------------------------------
# HTTP transport security
# ---------------------------------------------------------------------------


_HTTP_UNAUTHORIZED = 401
_HTTP_FORBIDDEN = 403


def is_loopback_host(host: str) -> bool:
    h = host.strip().strip("[]").lower()
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _host_without_port(value: str) -> str:
    value = value.strip().lower()
    if value.startswith("["):
        return value[1 : value.find("]")] if "]" in value else value
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


class MCPHTTPGuard:
    """ASGI middleware: bearer-token auth + Host/Origin checks for MCP over HTTP.

    * ``auth_token`` — requests must carry ``Authorization: Bearer <token>``
      (compared in constant time).
    * ``auth_tokens`` — ``{token: user}``, or ``token_verifier`` — a function from
      token to user id. Both record the user for ``MCPContext.user``.
    * ``health`` — answer ``GET /health`` before any other check.
    * ``allowed_hosts`` — permitted ``Host`` header names (DNS-rebinding
      protection for local servers). ``None`` disables the check.
    * ``allowed_origins`` — permitted ``Origin`` values; requests with any
      other Origin header are rejected. ``None`` means "no browser origins".
    """

    def __init__(
        self,
        app: Any,
        *,
        auth_token: str | None = None,
        allowed_hosts: list[str] | None = None,
        allowed_origins: list[str] | None = None,
        auth_tokens: Mapping[str, str] | None = None,
        token_verifier: TokenVerifier | None = None,
        health: bool = False,
    ) -> None:
        self.app = app
        self._tokens: list[tuple[bytes, str | None]] = []
        if auth_token:
            self._tokens.append((auth_token.encode(), None))
        for token, user in (auth_tokens or {}).items():
            if not token or not user:
                raise ValueError("auth_tokens needs a non-empty token and user in every entry.")
            self._tokens.append((token.encode(), user))
        self._verifier = token_verifier
        self._health = health
        self._hosts = {h.strip("[]").lower() for h in allowed_hosts} if allowed_hosts else None
        self._origins = {o.rstrip("/").lower() for o in allowed_origins or []}

    async def _authenticate(self, header: str) -> tuple[bool, str | None]:
        """Return ``(accepted, user)`` for an ``Authorization`` header."""
        scheme, _, credential = header.partition(" ")
        credential = credential.strip()
        # The scheme name is case-insensitive (RFC 9110).
        if scheme.lower() != "bearer" or not credential:
            return False, None
        supplied = credential.encode("latin-1")
        accepted, user = False, None
        for token, owner in self._tokens:  # no early exit: constant-time over all tokens
            if hmac.compare_digest(supplied, token):
                accepted, user = True, owner
        if not accepted and self._verifier is not None:
            verified = self._verifier(credential)
            user = await verified if inspect.isawaitable(verified) else verified
            accepted = bool(user)
        return accepted, user

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "").removeprefix(scope.get("root_path", ""))
        if self._health and scope.get("method") in ("GET", "HEAD") and path == "/health":
            await _send_body(send, 200, b'{"status":"ok"}', b"application/json")
            return
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])
        }
        host = _host_without_port(headers.get("host", ""))
        if self._hosts is not None and host not in self._hosts:
            await _deny(send, _HTTP_FORBIDDEN, "Host not allowed")
            return
        origin = headers.get("origin")
        if origin is not None and origin.rstrip("/").lower() not in self._origins:
            await _deny(send, _HTTP_FORBIDDEN, "Origin not allowed")
            return
        if self._tokens or self._verifier is not None:
            accepted, user = await self._authenticate(headers.get("authorization", ""))
            if not accepted:
                await _deny(send, _HTTP_UNAUTHORIZED, "Unauthorized")
                return
            scope = {**scope, USER_SCOPE_KEY: user}
        await self.app(scope, receive, send)


async def _send_body(send: Any, status: int, body: bytes, content_type: bytes) -> None:
    headers = [(b"content-type", content_type), (b"content-length", str(len(body)).encode())]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


async def _deny(send: Any, status: int, message: str) -> None:
    body = message.encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"text/plain; charset=utf-8"),
                (b"content-length", str(len(body)).encode()),
                (
                    (b"www-authenticate", b"Bearer")
                    if status == _HTTP_UNAUTHORIZED
                    else (b"x-deny", b"1")
                ),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
