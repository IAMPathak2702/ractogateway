"""Keep requests valid across provider-SDK major versions.

SDK methods such as ``anthropic.Anthropic().messages.create`` take explicit
keyword parameters (no ``**kwargs``).  When a major release drops one, a
request that still carries it fails with ``TypeError`` before anything is
sent — Anthropic SDK 2.x removed ``temperature`` / ``top_p`` / ``top_k``, for
example, while older Claude models still accept them on the wire.

:func:`fit_to_signature` moves every key the installed SDK method does not
declare into ``extra_body`` (which every Stainless-generated SDK accepts), so
the request body is unchanged and the call works on old and new SDKs alike.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any


@functools.lru_cache(maxsize=256)
def _accepted(fn: Callable[..., Any]) -> frozenset[str] | None:
    """Keyword names *fn* accepts, or ``None`` when it takes ``**kwargs`` / is opaque."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return None
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return None
    return frozenset(
        p.name
        for p in params
        if p.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )


def _unwrap(method: Any) -> Any:
    """The plain function behind a bound method (so the cache key is stable)."""
    return getattr(method, "__func__", method)


def fit_to_signature(method: Callable[..., Any], request: dict[str, Any]) -> dict[str, Any]:
    """Return *request* with keys *method* does not accept moved into ``extra_body``.

    Unchanged when the method takes ``**kwargs``, cannot be inspected, or
    has no ``extra_body`` parameter to move keys into.
    """
    try:
        accepted = _accepted(_unwrap(method))
    except TypeError:  # unhashable callable: inspect without caching
        accepted = _accepted.__wrapped__(_unwrap(method))
    if accepted is None or "extra_body" not in accepted:
        return request
    unknown = [key for key in request if key not in accepted]
    if not unknown:
        return request
    fitted = {k: v for k, v in request.items() if k in accepted}
    extra = dict(request.get("extra_body") or {})
    for key in unknown:
        extra.setdefault(key, request[key])
    fitted["extra_body"] = extra
    return fitted


__all__ = ["fit_to_signature"]
