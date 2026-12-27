"""Server-side runtime: who is calling, what they did before, and run-once calls.

* :class:`MCPServerSettings` — production limits.
* :class:`MCPContext` — injected into tools, resources and prompts that declare
  a parameter annotated with it.
* ``ServerRuntime`` — session / user memory, duplicate suppression, rate limits.

All memory lives in this process.  With several workers, route each session to
one worker (sticky sessions) or keep durable state in your own store.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import inspect
import json
import logging
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, get_args, get_type_hints

from pydantic import BaseModel, Field

from ractogateway.mcp._compat import sdk_attr, sdk_is_v2
from ractogateway.mcp._models import MCPToolResult
from ractogateway.tools.registry import ToolArgumentError, ToolRegistry

logger = logging.getLogger("ractogateway.mcp.server")

#: ``_meta`` entry that carries a client's idempotency key.
IDEMPOTENCY_META_KEY = "ractogateway/idempotencyKey"
#: ASGI scope entry in which the HTTP guard stores the authenticated user.
USER_SCOPE_KEY = "ractogateway.mcp_user"
#: From this protocol revision on, HTTP requests carry no session.
_SESSIONLESS_PROTOCOL = "2026-07-28"
_RATE_WINDOW_S = 60.0


class MCPServerSettings(BaseModel):
    """Production limits for :class:`~ractogateway.mcp.server.RactoMCPServer`."""

    tool_timeout: float | None = Field(
        default=None,
        gt=0,
        description="Seconds one call may take (and wait for a free slot). A sync tool keeps its "
        "thread, and its max_concurrency slot, until it returns.",
    )
    max_concurrency: int | None = Field(
        default=None, ge=1, description="Calls running at the same time; others wait."
    )
    max_output_chars: int | None = Field(
        default=None, ge=1, description="Longer tool results are cut to this length."
    )
    rate_limit_per_minute: int | None = Field(
        default=None, ge=1, description="Calls per minute for each user (or session)."
    )
    mask_errors: bool | None = Field(
        default=None,
        description="Send a generic message instead of exception text. Default: on for HTTP "
        "transports, off for stdio. The text itself is only logged at DEBUG level.",
    )
    dedupe_ttl: float = Field(
        default=300.0,
        ge=0,
        description="Seconds a finished call is remembered for duplicate suppression (0 = off).",
    )
    dedupe_max_entries: int = Field(default=1000, ge=1)
    session_ttl: float = Field(
        default=1800.0, gt=0, description="Idle seconds before a session or user is forgotten."
    )
    max_sessions: int = Field(
        default=10_000, ge=1, description="Sessions / users remembered; the oldest go first."
    )
    stateless: bool = Field(
        default=False,
        description="Streamable HTTP without sessions, for load balancers without sticky routing.",
    )

    model_config = {"frozen": True}


@dataclass
class _Memory:
    """What the server remembers about one session or one user."""

    owner: str | None = None
    state: dict[str, Any] = field(default_factory=dict)
    calls: int = 0
    recent: deque[float] = field(default_factory=deque)
    last_seen: float = 0.0


class MCPContext:
    """Caller information and memory for the current request.

    Declare a parameter annotated ``MCPContext`` in a tool, resource or prompt;
    it is filled in by the server and hidden from the client's schema::

        @server.tool
        def visit(ctx: MCPContext) -> str:
            '''Greet a returning user.'''
            return f"Hello {ctx.user}, call number {ctx.call_number}"
    """

    def __init__(
        self,
        *,
        transport: str,
        session: _Memory,
        user_memory: _Memory,
        session_id: str | None = None,
        user: str | None = None,
        client_name: str | None = None,
        request_id: str | int | None = None,
        idempotency_key: str | None = None,
        raw: Any = None,
    ) -> None:
        #: ``"stdio"``, ``"sse"`` or ``"streamable-http"``.
        self.transport = transport
        #: Connection id, or ``None`` for stateless HTTP.
        self.session_id = session_id
        #: Authenticated user (``auth_tokens`` / ``token_verifier``), else ``None``.
        self.user = user
        #: Name the client gives itself in the handshake; never authorise on it.
        self.client_name = client_name
        self.request_id = request_id
        self.idempotency_key = idempotency_key
        self._session = session
        self._user_memory = user_memory
        self._raw = raw
        #: Memory whose rate limit this call uses, and the caller's network address.
        self._limited = user_memory
        self._address = ""

    @property
    def state(self) -> dict[str, Any]:
        """Mutable memory of this session."""
        return self._session.state

    @property
    def user_state(self) -> dict[str, Any]:
        """Mutable memory of this user across sessions (the session's, if anonymous)."""
        return self._user_memory.state

    @property
    def call_number(self) -> int:
        """1 for this session's first tool call, 2 for its second, ... (duplicates excluded)."""
        return self._session.calls

    @property
    def user_call_number(self) -> int:
        """Like :attr:`call_number`, across all sessions of the authenticated user."""
        return self._user_memory.calls

    async def report_progress(
        self, progress: float, total: float | None = None, message: str | None = None
    ) -> None:
        """Send progress to the client; does nothing if the client did not ask for it."""
        raw = self._raw
        if raw is None:
            return
        if sdk_is_v2():
            await raw.session.report_progress(progress, total, message)
            return
        token = getattr(raw.meta, "progressToken", None)
        if token is not None:
            await raw.session.send_progress_notification(
                token, progress, total, message, related_request_id=str(raw.request_id)
            )


_current: ContextVar[MCPContext] = ContextVar("ractogateway_mcp_context")


def bind_context(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Return *fn* with its ``MCPContext`` parameter filled in and hidden from the schema."""
    try:
        hints = get_type_hints(fn)
        signature = inspect.signature(fn)
    except (TypeError, ValueError, NameError):
        return fn
    names = [
        n
        for n in signature.parameters
        if hints.get(n) is MCPContext or MCPContext in get_args(hints.get(n))
    ]
    if not names:
        return fn

    def _with_context(kwargs: dict[str, Any]) -> dict[str, Any]:
        return {**kwargs, **dict.fromkeys(names, _current.get())}

    bound: Any
    if inspect.iscoroutinefunction(fn):

        async def _async_bound(**kwargs: Any) -> Any:
            return await fn(**_with_context(kwargs))

        bound = _async_bound
    else:

        def _sync_bound(**kwargs: Any) -> Any:
            return fn(**_with_context(kwargs))

        bound = _sync_bound
    functools.update_wrapper(bound, fn)
    # Introspection must see the reduced signature, not the wrapped original.
    del bound.__wrapped__
    bound.__dict__.pop("_tool_schema", None)
    bound.__annotations__ = {k: v for k, v in hints.items() if k not in names}
    bound.__signature__ = signature.replace(
        parameters=[p for n, p in signature.parameters.items() if n not in names]
    )
    result: Callable[..., Any] = bound
    return result


class _Slot:
    """A concurrency slot held by a request and by the worker thread it may leave behind.

    The slot is free again when both are done.  Once the request has given up,
    a call still waiting for a thread is dropped instead of run.
    """

    def __init__(self, limit: asyncio.Semaphore | None) -> None:
        self._limit = limit
        self._loop = asyncio.get_running_loop()
        self._holders = 1
        self._lock = threading.Lock()

    def enter(self) -> bool:
        with self._lock:
            if not self._holders:
                return False
            self._holders += 1
            return True

    def leave(self) -> None:
        with self._lock:
            self._holders -= 1
            free = not self._holders
        if free and self._limit is not None:
            with contextlib.suppress(RuntimeError):  # the server stopped meanwhile
                self._loop.call_soon_threadsafe(self._limit.release)

    def run(self, fn: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
        """Call *fn* in the current worker thread while holding the slot."""
        if not self.enter():
            return None
        try:
            return fn(**kwargs)
        finally:
            self.leave()


class HandlerError(Exception):
    """User code failed, timed out or was refused; the message is safe to send."""


@dataclass
class _Call:
    fingerprint: str
    task: asyncio.Task[MCPToolResult]
    #: Keyed calls run to completion even if the client disconnects and retries.
    keyed: bool
    waiters: int = 0
    finished: float | None = None


def _meta_value(meta: Any, key: str) -> Any:
    if isinstance(meta, Mapping):
        return meta.get(key)
    return (getattr(meta, "model_extra", None) or {}).get(key)


class ServerRuntime:
    """Per-server memory shared by every connection of one running server."""

    def __init__(self, settings: MCPServerSettings, transport: str) -> None:
        if settings.mask_errors is None:
            settings = settings.model_copy(update={"mask_errors": transport != "stdio"})
        self.settings = settings
        self._transport = transport
        self._process_session = f"stdio-{uuid.uuid4().hex}"
        self._memory: OrderedDict[str, _Memory] = OrderedDict()
        self._calls: OrderedDict[tuple[str, str], _Call] = OrderedDict()
        self._slots = (
            asyncio.Semaphore(settings.max_concurrency) if settings.max_concurrency else None
        )

    # -- identity ------------------------------------------------------------

    def _remember(self, key: str, owner: str | None) -> _Memory:
        now = time.monotonic()
        while self._memory:
            oldest = next(iter(self._memory.values()))
            if now - oldest.last_seen < self.settings.session_ttl:
                break
            self._memory.popitem(last=False)
        entry = self._memory.pop(key, None) or _Memory(owner=owner)
        entry.last_seen = now
        self._memory[key] = entry
        while len(self._memory) > self.settings.max_sessions:
            self._memory.popitem(last=False)
        return entry

    def _session_id(self, raw: Any) -> str | None:
        """Session id validated by the transport, or ``None``.

        A sessionless request may carry any id it likes, so it is ignored there;
        trusting it would let a client read another session's memory.
        """
        if self._transport == "stdio":
            return self._process_session
        request = getattr(raw, "request", None)
        if request is None:
            return None
        if self._transport == "sse":
            value: str | None = request.query_params.get("session_id")
            return value
        if (
            self.settings.stateless
            or (getattr(raw, "protocol_version", None) or "") >= _SESSIONLESS_PROTOCOL
        ):
            return None
        header: str | None = request.headers.get("mcp-session-id")
        return header

    def context(self, raw: Any) -> MCPContext:
        """Build the context for one request and check who owns the session."""
        request = getattr(raw, "request", None)
        user: str | None = request.scope.get(USER_SCOPE_KEY) if request is not None else None
        session_id = self._session_id(raw)
        session = (
            self._remember(f"session:{session_id}", user) if session_id else _Memory(owner=user)
        )
        if session.owner != user:
            raise HandlerError("This session belongs to another user")
        user_memory = self._remember(f"user:{user}", user) if user is not None else session

        address = str(getattr(getattr(request, "client", None), "host", ""))
        params = getattr(raw.session, "client_params", None)
        info = sdk_attr(params, "clientInfo", "client_info") if params is not None else None
        key = _meta_value(raw.meta, IDEMPOTENCY_META_KEY)
        ctx = MCPContext(
            transport=self._transport,
            session=session,
            user_memory=user_memory,
            session_id=session_id,
            user=user,
            client_name=getattr(info, "name", None),
            request_id=raw.request_id,
            idempotency_key=key if isinstance(key, str) and key else None,
            raw=raw,
        )
        ctx._address = address
        if user is None and session_id is None:  # stateless and anonymous: limit by address
            ctx._limited = self._remember(f"address:{address}", None)
        return ctx

    def check_rate(self, ctx: MCPContext) -> None:
        """Count one call against the caller's limit; raise when it is used up."""
        memory = ctx._limited
        limit = self.settings.rate_limit_per_minute
        if limit is None:
            return
        now = time.monotonic()
        while memory.recent and now - memory.recent[0] >= _RATE_WINDOW_S:
            memory.recent.popleft()
        if len(memory.recent) >= limit:
            wait = int(_RATE_WINDOW_S - (now - memory.recent[0])) + 1
            raise HandlerError(f"Rate limit exceeded; retry in {wait}s")
        memory.recent.append(now)

    # -- running user code ---------------------------------------------------

    async def invoke(
        self, ctx: MCPContext, registry: ToolRegistry, name: str, args: dict[str, Any]
    ) -> Any:
        """Run a registered callable with *ctx* bound; raise :class:`HandlerError` on failure."""
        _current.set(ctx)
        if self._slots is not None:
            try:
                await asyncio.wait_for(self._slots.acquire(), self.settings.tool_timeout)
            except asyncio.TimeoutError:
                raise HandlerError("The server is busy; retry later") from None
        slot = _Slot(self._slots)
        try:
            return await invoke(registry, name, args, self.settings, slot)
        finally:
            slot.leave()

    async def call_tool(
        self, raw: Any, registry: ToolRegistry, name: str, args: dict[str, Any]
    ) -> MCPToolResult:
        """Run one tool call once, however often the client sends it."""
        try:
            ctx = self.context(raw)
        except HandlerError as exc:
            return MCPToolResult(content=str(exc), is_error=True)

        slot = self._dedupe_slot(ctx)
        if slot is None:
            return await self._execute(ctx, registry, name, args)
        canonical = json.dumps([name, args], sort_keys=True, default=str)
        fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
        self._forget_calls()
        call = self._calls.get(slot)
        if call is not None and call.fingerprint != fingerprint:
            if call.keyed:
                return MCPToolResult(
                    content="Idempotency key was already used for a different call", is_error=True
                )
            return await self._execute(ctx, registry, name, args)
        if call is None:
            task = asyncio.create_task(self._execute(ctx, registry, name, args))
            call = _Call(fingerprint, task, keyed=ctx.idempotency_key is not None)
            self._calls[slot] = call
            task.add_done_callback(functools.partial(self._finished, slot))
        else:
            logger.info("MCP tool %r: duplicate request joined to the original call", name)
        call.waiters += 1
        try:
            return await asyncio.shield(call.task)
        finally:
            call.waiters -= 1
            if not call.waiters and not call.keyed:
                call.task.cancel()  # no-op when finished; else the client cancelled

    def _dedupe_slot(self, ctx: MCPContext) -> tuple[str, str] | None:
        if not self.settings.dedupe_ttl:
            return None
        if ctx.idempotency_key is not None:
            # Without a user, the address: a session id would not survive the
            # reconnect that an idempotency key exists for.
            owner = f"user:{ctx.user}" if ctx.user is not None else f"address:{ctx._address}"
            return owner, f"key:{ctx.idempotency_key}"
        if ctx.session_id is not None and ctx.request_id is not None:
            # JSON-RPC ids are unique within a session, so a repeat is a resend.
            return f"session:{ctx.session_id}", f"id:{ctx.request_id!r}"
        return None

    def _finished(self, slot: tuple[str, str], task: asyncio.Task[MCPToolResult]) -> None:
        call = self._calls.get(slot)
        if call is None or call.task is not task:
            return
        if task.cancelled() or task.exception() is not None or task.result().is_error:
            del self._calls[slot]  # failures may be retried
        else:
            call.finished = time.monotonic()
            self._calls.move_to_end(slot)

    def _forget_calls(self) -> None:
        now = time.monotonic()
        excess = len(self._calls) - self.settings.dedupe_max_entries + 1
        for slot, call in list(self._calls.items()):
            if call.finished is None:
                continue
            if excess <= 0 and now - call.finished < self.settings.dedupe_ttl:
                break  # finished calls are in completion order
            del self._calls[slot]
            excess -= 1

    async def _execute(
        self, ctx: MCPContext, registry: ToolRegistry, name: str, args: dict[str, Any]
    ) -> MCPToolResult:
        try:
            self.check_rate(ctx)
        except HandlerError as exc:
            return MCPToolResult(content=str(exc), is_error=True)
        ctx._session.calls += 1
        if ctx._user_memory is not ctx._session:
            ctx._user_memory.calls += 1
        started = time.perf_counter()
        result = await as_tool_result(self.invoke(ctx, registry, name, args), self.settings)
        logger.info(
            "MCP tool call tool=%r user=%r session=%s ok=%s ms=%.0f",
            name,
            ctx.user,
            (ctx.session_id or "-")[:12],
            not result.is_error,
            (time.perf_counter() - started) * 1000,
        )
        return result


async def invoke(
    registry: ToolRegistry,
    name: str,
    arguments: dict[str, Any],
    settings: MCPServerSettings,
    slot: _Slot | None = None,
) -> Any:
    """Validate *arguments* and run the callable; failures raise :class:`HandlerError`."""
    fn = registry.get_callable(name)
    if fn is None:
        raise HandlerError(f"Unknown tool {name!r}. Available: {sorted(registry.tools)}")
    try:
        args = registry.validate_arguments(name, arguments)
    except ToolArgumentError as exc:
        raise HandlerError(f"Invalid arguments for {name!r}: {exc}") from exc

    async def _run() -> Any:
        if inspect.iscoroutinefunction(fn):
            return await fn(**args)
        value = await asyncio.to_thread((slot or _Slot(None)).run, fn, args)
        if inspect.isawaitable(value):  # async __call__, partial of a coroutine, ...
            value = await value
        return value

    task = asyncio.ensure_future(_run())
    try:
        done, _ = await asyncio.wait({task}, timeout=settings.tool_timeout)
        if not done:
            logger.warning("MCP handler %r timed out after %ss", name, settings.tool_timeout)
            raise HandlerError(f"{name!r} timed out after {settings.tool_timeout}s")
        return task.result()
    except HandlerError:
        raise
    except Exception as exc:  # boundary: user code; logged and converted to a client-safe error
        logger.warning("MCP handler %r raised %s", name, type(exc).__name__)
        logger.debug("MCP handler %r failed", name, exc_info=exc)
        text = f"{name!r} failed" if settings.mask_errors else f"{type(exc).__name__}: {exc}"
        raise HandlerError(text) from exc
    finally:
        task.cancel()  # no-op when finished


def result_text(value: Any) -> str:
    """Text sent to the client: strings as-is, everything else as JSON."""
    if isinstance(value, str):
        return value
    from pydantic_core import PydanticSerializationError, to_json

    try:
        return to_json(value, fallback=str).decode("utf-8")
    except (PydanticSerializationError, ValueError):  # e.g. non-UTF-8 bytes, cycles
        return str(value)


def _cut(text: str, limit: int) -> str:
    """*text* cut to *limit* characters, ending in a marker when there is room for one."""
    marker = f"... [truncated from {len(text)} characters]"
    if len(marker) >= limit:
        return text[:limit]
    return text[: limit - len(marker)] + marker


async def as_tool_result(pending: Awaitable[Any], settings: MCPServerSettings) -> MCPToolResult:
    """Await a handler and turn its value or failure into a tool result."""
    try:
        value = await pending
    except HandlerError as exc:
        return MCPToolResult(content=str(exc), is_error=True)
    result = (
        value if isinstance(value, MCPToolResult) else MCPToolResult(content=result_text(value))
    )
    limit = settings.max_output_chars
    if limit is not None and len(result.content) > limit:
        result = result.model_copy(update={"content": _cut(result.content, limit)})
    return result
