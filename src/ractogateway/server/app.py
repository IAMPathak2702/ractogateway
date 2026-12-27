"""OpenAI-compatible HTTP gateway built on Starlette.

Any OpenAI client — in any language — can talk to every provider
RactoGateway supports, with fallback, retries, guardrails and budgets
applied centrally::

    ractogateway serve --port 8000 --model smart=anthropic/claude-sonnet-5-5,openai/gpt-5.5

    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
    client.chat.completions.create(model="smart", messages=[{"role": "user", "content": "Hi"}])

Endpoints: ``POST /v1/chat/completions`` (JSON or SSE stream),
``POST /v1/embeddings``, ``GET /v1/models``, ``GET /health``.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import hmac
import json
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from starlette.requests import Request
    from starlette.responses import Response

from ractogateway.budget import BudgetExceededError, SpendBudget
from ractogateway.exceptions import (
    RactoGatewayAPIError,
    RactoGatewayAuthError,
    RactoGatewayError,
    RactoGatewayRateLimitError,
    RactoGatewayTimeoutError,
)
from ractogateway.server._config import GatewayServerConfig
from ractogateway.server._convert import (
    RequestError,
    chunk_payload,
    new_completion_id,
    stream_finish,
    to_chat_config,
    to_completion,
    to_embedding_list,
)


def _require_starlette() -> Any:
    try:
        import starlette
    except ImportError as exc:
        raise ImportError(
            "The gateway server needs Starlette and Uvicorn. "
            "Install them with:  pip install ractogateway[server]"
        ) from exc
    return starlette


_HTTP_SERVER_ERROR = 500
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class _RequestCounter:
    """In-process fixed one-minute window request counter per client."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._lock = threading.Lock()
        self._window = 0
        self._counts: dict[str, int] = {}

    def allow(self, client: str) -> bool:
        window = int(time.time()) // 60
        with self._lock:
            if window != self._window:
                self._window = window
                self._counts.clear()
            count = self._counts.get(client, 0)
            if count >= self.limit:
                return False
            self._counts[client] = count + 1
            return True


class ModelNotFoundError(LookupError):
    """The requested model is neither an alias nor an allowed model string."""


class KitRegistry:
    """Builds and caches one (guarded, fallback-capable) kit per model name."""

    def __init__(self, config: GatewayServerConfig, kits: dict[str, Any] | None = None) -> None:
        self.config = config
        self._kits: dict[str, Any] = dict(kits or {})
        self._prebuilt = set(self._kits)
        self._lock = threading.Lock()
        self._budget = (
            SpendBudget(config.budget_usd_per_day, window_seconds=86_400.0)
            if config.budget_usd_per_day
            else None
        )
        self._guards = self._build_guards()

    def _build_guards(self) -> list[Any]:
        from ractogateway.guardrails import MaxLengthGuard, PIIRedactor, PromptInjectionGuard

        guards: list[Any] = []
        if self.config.max_input_chars:
            guards.append(MaxLengthGuard(self.config.max_input_chars))
        if self.config.block_prompt_injection:
            guards.append(PromptInjectionGuard())
        if self.config.pii_redaction:
            guards.append(PIIRedactor())
        return guards

    def model_names(self) -> list[str]:
        """Names advertised by ``/v1/models``."""
        return sorted({*self.config.models, *self._prebuilt})

    def _build(self, name: str) -> Any:
        from ractogateway.factory import get_kit
        from ractogateway.fallback import FallbackKit

        retry = self.config.retry
        options = dict(self.config.kit_options)
        spec = self.config.models.get(name)
        if spec is None:
            if not self.config.allow_any_model:
                raise ModelNotFoundError(name)
            spec = name
        try:
            if isinstance(spec, list):
                return FallbackKit(spec, retry=retry, **options)
            return get_kit(spec, retry=retry, **options)
        except ValueError as exc:
            raise ModelNotFoundError(f"{name}: {exc}") from exc

    def get(self, name: str) -> Any:
        """Return the kit serving *name*, wrapped with guards / budget if configured."""
        with self._lock:
            kit = self._kits.get(name)
            if kit is None:
                kit = self._build(name)
                self._kits[name] = kit
        if self._guards or self._budget is not None:
            from ractogateway.guardrails import GuardedKit

            return GuardedKit(kit, guardrails=self._guards, budget=self._budget)
        return kit


def _error(status: int, message: str, err_type: str, code: str | None = None) -> Response:
    from starlette.responses import JSONResponse

    return JSONResponse(
        {"error": {"message": message, "type": err_type, "code": code, "param": None}},
        status_code=status,
    )


class _BodyTooLargeError(ValueError):
    """The request body exceeds ``max_body_bytes``."""


def _public_message(exc: BaseException, status: int) -> str:
    """Message safe to return to the client.

    Client errors (4xx) explain what was wrong.  Server and upstream errors
    return a generic message, so provider error text (which can contain
    upstream details) does not leak to callers.
    """
    if status < _HTTP_SERVER_ERROR:
        return str(exc)
    generic = {
        502: "upstream provider error",
        504: "upstream timeout",
        501: "provider not installed on the gateway",
    }
    return generic.get(status, "internal error")


ErrorInfo = tuple[int, str, str]  # (HTTP status, OpenAI error type, code)


@functools.lru_cache(maxsize=1)
def _error_table() -> tuple[tuple[type[BaseException], ErrorInfo], ...]:
    """The first matching class decides, so subclasses come before their bases."""
    from ractogateway.fallback import AllProvidersFailedError
    from ractogateway.guardrails import GuardrailViolation

    return (
        (_BodyTooLargeError, (413, "invalid_request_error", "request_too_large")),
        (asyncio.TimeoutError, (504, "api_error", "request_timeout")),
        (RequestError, (400, "invalid_request_error", "invalid_request")),
        (ModelNotFoundError, (404, "invalid_request_error", "model_not_found")),
        (GuardrailViolation, (400, "invalid_request_error", "guardrail_violation")),
        (BudgetExceededError, (429, "insufficient_quota", "budget_exceeded")),
        (RactoGatewayRateLimitError, (429, "rate_limit_error", "rate_limit_exceeded")),
        (RactoGatewayTimeoutError, (504, "api_error", "upstream_timeout")),
        (RactoGatewayAuthError, (502, "api_error", "upstream_auth_error")),
        (AllProvidersFailedError, (502, "api_error", "all_providers_failed")),
        (RactoGatewayAPIError, (502, "api_error", "upstream_error")),
        (RactoGatewayError, (502, "api_error", "gateway_error")),
        (ImportError, (501, "api_error", "provider_not_installed")),
    )


def _map_exception(exc: BaseException) -> ErrorInfo:
    """HTTP status, OpenAI error type and code for an exception."""
    unknown: ErrorInfo = (500, "server_error", "internal_error")
    info = next((info for kind, info in _error_table() if isinstance(exc, kind)), unknown)
    if info[2] == "upstream_error" and isinstance(exc, RactoGatewayAPIError):
        status = exc.status_code or 502
        if 400 <= status < _HTTP_SERVER_ERROR:  # noqa: PLR2004 - the provider says the request was wrong
            return status, "invalid_request_error", "upstream_rejected"
    return info


async def _sse(
    kit: Any, config: Any, model: str, include_usage: bool, extra: dict[str, Any]
) -> AsyncIterator[str]:
    """Server-sent events in the OpenAI chunk format; errors become an error event."""
    cid, created = new_completion_id(), int(time.time())

    def frame(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload)}\n\n"

    yield frame(chunk_payload(cid, model, created, delta={"role": "assistant", "content": ""}))
    final = None
    try:
        async for chunk in kit.astream(config, **extra):
            if chunk.delta.text:
                yield frame(
                    chunk_payload(cid, model, created, delta={"content": chunk.delta.text})
                )
            if chunk.is_final:
                final = chunk
    except Exception as exc:  # noqa: BLE001 - HTTP boundary: every error is mapped to an SSE error frame
        status, err_type, code = _map_exception(exc)
        message = _public_message(exc, status)
        yield frame({"error": {"message": message, "type": err_type, "code": code}})
        yield "data: [DONE]\n\n"
        return
    reason, usage = stream_finish(final) if final is not None else ("stop", None)
    yield frame(chunk_payload(cid, model, created, delta={}, finish_reason=reason))
    if include_usage and usage is not None:
        yield frame(chunk_payload(cid, model, created, delta={}, usage=usage))
    yield "data: [DONE]\n\n"


_Handler = Callable[["_Gateway", "Request", dict[str, Any], str], Awaitable["Response"]]


def _model_route(
    handle: _Handler,
) -> Callable[[_Gateway, Request], Coroutine[Any, Any, Response]]:
    """Authenticate, rate-limit and parse a request that names a model; map its errors."""

    async def endpoint(self: _Gateway, request: Request) -> Response:
        refused = self.refuse_unauthorised(request) or self.refuse_over_limit(request)
        if refused is not None:
            return refused
        try:
            body = await self.json_body(request)
            model = body.get("model")
            if not isinstance(model, str) or not model:
                raise RequestError("'model' is required")
            return await handle(self, request, body, model)
        except Exception as exc:  # noqa: BLE001 - HTTP boundary: every error is mapped to a status code
            status, err_type, code = _map_exception(exc)
            return _error(status, _public_message(exc, status), err_type, code)

    return endpoint


class _Gateway:
    """The HTTP endpoints of one server and the checks in front of them."""

    def __init__(self, cfg: GatewayServerConfig, registry: KitRegistry) -> None:
        self.cfg = cfg
        self.registry = registry
        self._key_digests = [hashlib.sha256(k.encode()).digest() for k in cfg.api_keys]
        limit = cfg.max_requests_per_minute
        self._counter = _RequestCounter(limit) if limit else None

    # -- checks ---------------------------------------------------------------

    def client_id(self, request: Request, body: dict[str, Any]) -> str | None:
        """Identity used for budgets and rate limits.

        With API keys configured it is always derived from the (verified) key,
        so a caller cannot pick another identity through the body.  Without
        keys there is no authentication, and the optional body ``user`` is used.
        """
        auth = request.headers.get("authorization", "")
        if self._key_digests and auth.lower().startswith("bearer "):
            return "key-" + hashlib.sha256(auth[7:].strip().encode()).hexdigest()[:12]
        user = body.get("user")
        if isinstance(user, str) and user:
            return "user-" + user[:128]
        client = request.client
        return f"ip-{client.host}" if client is not None else None

    def _authorised(self, request: Request) -> bool:
        if not self._key_digests:
            return True
        auth = request.headers.get("authorization", "")
        if not auth.lower().startswith("bearer "):
            return False
        digest = hashlib.sha256(auth[7:].strip().encode()).digest()
        return any(hmac.compare_digest(digest, d) for d in self._key_digests)

    def refuse_unauthorised(self, request: Request) -> Response | None:
        if self._authorised(request):
            return None
        return _error(401, "invalid API key", "invalid_request_error", "invalid_api_key")

    def refuse_over_limit(self, request: Request) -> Response | None:
        if self._counter is None:
            return None
        if self._counter.allow(self.client_id(request, {}) or "anonymous"):
            return None
        return _error(429, "too many requests", "rate_limit_error", "rate_limit_exceeded")

    async def json_body(self, request: Request) -> dict[str, Any]:
        limit = self.cfg.max_body_bytes
        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > limit:
            raise _BodyTooLargeError(f"request body exceeds {limit} bytes")
        raw = await request.body()
        if len(raw) > limit:
            raise _BodyTooLargeError(f"request body exceeds {limit} bytes")
        try:
            body = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RequestError("request body must be JSON") from exc
        if not isinstance(body, dict):
            raise RequestError("request body must be a JSON object")
        return body

    # -- endpoints ------------------------------------------------------------

    async def health(self, _: Request) -> Response:
        from starlette.responses import JSONResponse

        return JSONResponse({"status": "ok"})

    async def list_models(self, request: Request) -> Response:
        from starlette.responses import JSONResponse

        refused = self.refuse_unauthorised(request)
        if refused is not None:
            return refused
        created = int(time.time())
        data = [
            {"id": name, "object": "model", "created": created, "owned_by": "ractogateway"}
            for name in self.registry.model_names()
        ]
        return JSONResponse({"object": "list", "data": data})

    @_model_route
    async def chat_completions(
        self, request: Request, body: dict[str, Any], model: str
    ) -> Response:
        from starlette.responses import JSONResponse, StreamingResponse

        config = to_chat_config(body, prompt_caching=self.cfg.prompt_caching)
        kit = self.registry.get(model)
        guarded = hasattr(kit, "guardrails")
        extra = {"user_id": self.client_id(request, body)} if guarded else {}
        if not body.get("stream"):
            response = await asyncio.wait_for(
                kit.achat(config, **extra), timeout=self.cfg.request_timeout_s
            )
            return JSONResponse(to_completion(response, model))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        return StreamingResponse(
            _sse(kit, config, model, include_usage, extra),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    def _provider_model(self, name: str) -> str | None:
        """Model id behind *name*; ``None`` lets a pre-built kit use its own default."""
        from ractogateway.factory import parse_model_string

        target = self.cfg.models.get(name, name)
        if not isinstance(target, str):
            return None
        try:
            return parse_model_string(target).model
        except ValueError:
            return None

    @_model_route
    async def embeddings(self, _: Request, body: dict[str, Any], model: str) -> Response:
        from starlette.responses import JSONResponse

        from ractogateway._models.embedding import EmbeddingConfig

        raw = body.get("input")
        texts = [raw] if isinstance(raw, str) else raw
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
            raise RequestError("'input' must be a string or a list of strings", param="input")
        kit = self.registry.get(model)
        if not callable(getattr(kit, "aembed", None)):
            return _error(400, f"{model!r} does not support embeddings", "invalid_request_error")
        fields: dict[str, Any] = {"texts": texts, "model": self._provider_model(model)}
        dims = body.get("dimensions")
        if dims is not None:
            if isinstance(dims, bool) or not isinstance(dims, int) or dims <= 0:
                raise RequestError("'dimensions' must be a positive integer", param="dimensions")
            fields["dimensions"] = dims
        result = await asyncio.wait_for(
            kit.aembed(EmbeddingConfig(**fields)), timeout=self.cfg.request_timeout_s
        )
        vectors = [v.embedding for v in sorted(result.vectors, key=lambda v: v.index)]
        return JSONResponse(to_embedding_list(vectors, result.model or model, result.usage))


def create_app(
    config: GatewayServerConfig | None = None,
    *,
    kits: dict[str, Any] | None = None,
) -> Any:
    """Create the Starlette ASGI app.

    Parameters
    ----------
    config:
        Server settings; defaults to :class:`GatewayServerConfig()`.
    kits:
        Pre-built kits keyed by the model name clients request (for full
        control over kit construction, or for tests).
    """
    _require_starlette()
    from starlette.applications import Starlette
    from starlette.routing import Route

    cfg = config or GatewayServerConfig()
    gateway = _Gateway(cfg, KitRegistry(cfg, kits))
    app = Starlette(
        routes=[
            Route("/health", gateway.health, methods=["GET"]),
            Route("/v1/models", gateway.list_models, methods=["GET"]),
            Route("/v1/chat/completions", gateway.chat_completions, methods=["POST"]),
            Route("/v1/embeddings", gateway.embeddings, methods=["POST"]),
        ]
    )
    app.state.registry = gateway.registry
    return app


def serve(
    config: GatewayServerConfig | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    kits: dict[str, Any] | None = None,
    allow_unauthenticated: bool = False,
) -> None:
    """Run the gateway with Uvicorn (blocking).

    Refuses to bind a non-loopback *host* without ``api_keys`` (anyone who can
    reach the port could spend your provider credits) unless
    ``allow_unauthenticated=True`` (e.g. auth is enforced by a proxy in front).
    """
    cfg = config or GatewayServerConfig()
    if host not in _LOOPBACK_HOSTS and not cfg.api_keys and not allow_unauthenticated:
        raise ValueError(
            f"Refusing to serve on {host!r} without api_keys. Set api_keys, bind "
            "127.0.0.1, or pass allow_unauthenticated=True if a proxy enforces auth."
        )
    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError(
            "The gateway server needs Uvicorn. Install it with:  pip install ractogateway[server]"
        ) from exc
    uvicorn.run(create_app(cfg, kits=kits), host=host, port=port)
