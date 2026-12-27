"""Unified exception hierarchy for RactoGateway.

All provider-specific SDK errors (``openai.APITimeoutError``,
``anthropic.APITimeoutError``, ``google.api_core.exceptions.*``, etc.) are
caught by the adapters and re-raised as one of these classes so callers
never need to import provider packages just to handle errors.

Example::

    from ractogateway.exceptions import RactoGatewayTimeoutError

    try:
        response = kit.chat(config)
    except RactoGatewayTimeoutError:
        # Retry or surface a user-friendly message.
        ...
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator


class RactoGatewayError(Exception):
    """Base class for every RactoGateway runtime error."""


class RactoGatewayTimeoutError(RactoGatewayError):
    """The upstream provider did not respond within the allowed time."""


class RactoGatewayAPIError(RactoGatewayError):
    """The upstream provider returned an error response.

    Attributes
    ----------
    status_code:
        HTTP status code returned by the provider, when available.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RactoGatewayRateLimitError(RactoGatewayAPIError):
    """The provider rejected the call because a rate limit or quota was hit (HTTP 429).

    Subclasses :class:`RactoGatewayAPIError`, so existing ``except`` blocks
    keep working.

    Attributes
    ----------
    retry_after:
        Seconds the provider asked the caller to wait (from the
        ``Retry-After`` header), when it sent one.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 429,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code)
        self.retry_after = retry_after


class RactoGatewayConnectionError(RactoGatewayAPIError):
    """The provider could not be reached (DNS, refused connection, reset socket).

    Subclasses :class:`RactoGatewayAPIError` with ``status_code=None``.
    """


class RactoGatewayAuthError(RactoGatewayError):
    """API key missing, invalid, or not authorised for the requested resource."""


class ResponseModelValidationError(RactoGatewayError):
    """Raised when ``response_model`` validation cannot be satisfied.

    The LLM returned structurally valid JSON but Pydantic rejected it (e.g.
    a field value was out of range) and all automatic retry attempts were
    exhausted.

    Attributes
    ----------
    attempts:
        Total number of API calls made (1 initial + N retries).
    last_error:
        The final :class:`pydantic.ValidationError` that triggered this
        exception.
    raw_response:
        The LLM's raw text from the last attempt, available for inspection
        or manual recovery.

    Example::

        from ractogateway.exceptions import ResponseModelValidationError

        try:
            response = kit.chat(config)
        except ResponseModelValidationError as e:
            print(e.last_error)       # Pydantic ValidationError details
            print(e.raw_response)     # raw JSON string from the LLM
            print(e.attempts)         # how many times we tried
    """

    def __init__(
        self,
        message: str,
        *,
        attempts: int,
        last_error: Exception,
        raw_response: str | None = None,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.last_error = last_error
        self.raw_response = raw_response


# ---------------------------------------------------------------------------
# Internal helper — not part of the public API surface but importable.
# ---------------------------------------------------------------------------

_TIMEOUT_MARKERS: frozenset[str] = frozenset({"Timeout", "timeout", "DeadlineExceeded"})
_RATE_LIMIT_MARKERS: frozenset[str] = frozenset(
    {"RateLimit", "ResourceExhausted", "TooManyRequests", "Throttl"}
)
_CONNECTION_MARKERS: frozenset[str] = frozenset({"APIConnectionError", "ConnectError"})


def _retry_after_seconds(exc: Exception) -> float | None:
    """Read ``Retry-After`` / ``retry-after-ms`` from an SDK exception's response."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return None
    try:
        ms = headers.get("retry-after-ms")
        if ms is not None:
            return max(float(ms) / 1000.0, 0.0)
        value = headers.get("retry-after")
        if value is not None:
            return max(float(value), 0.0)
    except (TypeError, ValueError):
        return None
    return None


def _status_of(exc: Exception) -> int | None:
    """Best-effort HTTP status from OpenAI/Anthropic (``status_code``) or Google (``code``)."""
    for attr in ("status_code", "code", "status"):
        raw = getattr(exc, attr, None)
        if isinstance(raw, int) and 100 <= raw <= 599:  # noqa: PLR2004
            return raw
    return None


_AUTH_MARKERS: frozenset[str] = frozenset(
    {"Authentication", "Unauthorized", "Forbidden", "PermissionDenied", "Unauthenticated"}
)


def _wrap_provider_error(exc: Exception, provider: str) -> Exception:
    """Classify a raw provider SDK exception as a :class:`RactoGatewayError`.

    Uses type-name inspection so that provider packages (``openai``,
    ``anthropic``, ``google-genai``) do not need to be imported at the
    module level of any adapter.

    Parameters
    ----------
    exc:
        The original exception from the provider SDK.
    provider:
        Short provider name used in the error message (e.g. ``"openai"``).

    Returns
    -------
    Exception
        A normalised :class:`RactoGatewayError` for provider-originated
        exceptions, or the original exception when it is a plain built-in
        Python error.
    """
    # Preserve built-in exceptions (e.g. RuntimeError injected by tests or
    # programmer errors) so they are not masked as provider API failures.
    if type(exc).__module__ == "builtins":
        return exc

    type_name = type(exc).__name__
    message = f"[{provider}] {exc}"

    if any(marker in type_name for marker in _TIMEOUT_MARKERS):
        return RactoGatewayTimeoutError(message)

    if any(marker in type_name for marker in _AUTH_MARKERS):
        return RactoGatewayAuthError(message)

    status_code = _status_of(exc)
    if status_code == 429 or any(m in type_name for m in _RATE_LIMIT_MARKERS):  # noqa: PLR2004
        return RactoGatewayRateLimitError(
            message, status_code=status_code or 429, retry_after=_retry_after_seconds(exc)
        )
    if status_code is None and any(m in type_name for m in _CONNECTION_MARKERS):
        return RactoGatewayConnectionError(message)
    return RactoGatewayAPIError(message, status_code=status_code)


@contextlib.contextmanager
def provider_errors(provider: str) -> Iterator[None]:
    """Translate any provider-SDK exception raised inside the block.

    This is the single boundary between provider SDKs and the library:
    every SDK raises its own exception hierarchy (``openai.APIError``,
    ``anthropic.APIStatusError``, ``google.genai.errors.APIError``,
    ``httpx`` transport errors ...), which :func:`_wrap_provider_error`
    classifies by name and status.  A :class:`RactoGatewayError` passes
    through unchanged; built-in exceptions (programming errors) are re-raised
    as they are.  Works around ``await`` expressions too::

        with provider_errors("openai"):
            response = await client.chat.completions.create(**request)
    """
    try:
        yield
    except RactoGatewayError:
        raise
    except Exception as exc:  # boundary: cleaned up / converted, then re-raised
        wrapped = _wrap_provider_error(exc, provider)
        if wrapped is exc:
            raise
        raise wrapped from exc
