"""Reuse provider SDK clients instead of building one per request.

Building an ``OpenAI()`` / ``Anthropic()`` / ``InferenceClient()`` per call
creates a fresh HTTP connection pool and TLS handshake every time and leaks
unclosed async clients.  :class:`ClientCache` keeps:

* one sync client per owner (adapter or kit), and
* one async client per owner **per event loop** (async HTTP clients are bound
  to the loop that created them; a weak key lets the entry vanish with the loop).

Timeouts
--------
:func:`request_timeout` is the per-request timeout (seconds) passed to every
SDK client.  Default 300 s; override with the ``RACTOGATEWAY_REQUEST_TIMEOUT``
environment variable (``0`` or ``none`` = SDK default).
"""

from __future__ import annotations

import asyncio
import os
import threading
import weakref
from collections.abc import Callable
from typing import Any

DEFAULT_REQUEST_TIMEOUT_S = 300.0


def request_timeout() -> float | None:
    """Per-request timeout in seconds for provider SDK clients (``None`` = SDK default)."""
    raw = os.environ.get("RACTOGATEWAY_REQUEST_TIMEOUT")
    if raw is None or not raw.strip():
        return DEFAULT_REQUEST_TIMEOUT_S
    if raw.strip().lower() in {"0", "none", "off"}:
        return None
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_REQUEST_TIMEOUT_S
    return value if value > 0 else None


class ClientCache:
    """Thread-safe holder for one sync client and one async client per event loop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sync: Any | None = None
        self._async: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Any] = (
            weakref.WeakKeyDictionary()
        )

    def sync(self, factory: Callable[[], Any]) -> Any:
        """Return the cached sync client, creating it with *factory* once."""
        client = self._sync
        if client is None:
            with self._lock:
                if self._sync is None:
                    self._sync = factory()
                client = self._sync
        return client

    def async_(self, factory: Callable[[], Any]) -> Any:
        """Return the async client for the running loop (new loop -> new client)."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return factory()
        with self._lock:
            client = self._async.get(loop)
            if client is None:
                client = factory()
                self._async[loop] = client
        return client

    def clear(self) -> list[Any]:
        """Forget every cached client and return them (so the caller can close them)."""
        with self._lock:
            clients = [c for c in (self._sync, *self._async.values()) if c is not None]
            self._sync = None
            self._async = weakref.WeakKeyDictionary()
        return clients


def cache_for(owner: Any) -> ClientCache:
    """The :class:`ClientCache` attached to *owner*, created on first use."""
    cache: ClientCache | None = owner.__dict__.get("_racto_client_cache")
    if cache is None:
        # dict.setdefault is atomic in CPython, so two threads get the same cache.
        cache = owner.__dict__.setdefault("_racto_client_cache", ClientCache())
    return cache


__all__ = ["DEFAULT_REQUEST_TIMEOUT_S", "ClientCache", "cache_for", "request_timeout"]
