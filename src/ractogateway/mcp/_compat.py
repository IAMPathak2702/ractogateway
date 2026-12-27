"""Small helpers that hide the differences between ``mcp`` SDK 1.x and 2.x.

SDK 2.x renamed model attributes to snake_case (``inputSchema`` ->
``input_schema``), replaced the decorator-based low-level server with
constructor handlers, and takes timeouts as seconds.  Nothing here imports
``mcp`` at module load time.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from collections.abc import Callable, Coroutine, Iterator
from importlib.metadata import PackageNotFoundError, version
from io import TextIOWrapper
from typing import Any, TypeVar

T = TypeVar("T")

_SDK_V2 = 2


def sdk_is_v2() -> bool:
    """``True`` when the installed ``mcp`` SDK is 2.x or newer."""
    try:
        return int(version("mcp").split(".", 1)[0]) >= _SDK_V2
    except (PackageNotFoundError, ValueError):
        return False


def sdk_attr(obj: Any, camel: str, snake: str, default: Any = None) -> Any:
    """Read an SDK model attribute under its 1.x (camel) or 2.x (snake) name."""
    return getattr(obj, camel) if hasattr(obj, camel) else getattr(obj, snake, default)


def run_sync(factory: Callable[[], Coroutine[Any, Any, T]], message: str) -> T:
    """Run ``factory()`` with :func:`asyncio.run`; raise *message* inside a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(factory())
    raise RuntimeError(message)


@contextlib.contextmanager
def protected_stdio() -> Iterator[tuple[Any, Any]]:
    """Yield private UTF-8 ``(stdin, stdout)`` streams for the stdio transport.

    While active, fd 1 points at stderr and fd 0 at the null device, so a
    ``print()`` in a tool (or a child process it starts) cannot corrupt or
    consume the JSON-RPC stream.  SDK 2.x does this itself; 1.x does not.
    """
    sys.stdout.flush()
    wire_in, wire_out = os.dup(0), os.dup(1)
    try:
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.close(null)
        os.dup2(2, 1)
        # closefd=False: the SDK's reader thread may still block on the descriptor.
        yield (
            TextIOWrapper(
                os.fdopen(wire_in, "rb", closefd=False), encoding="utf-8", errors="replace"
            ),
            TextIOWrapper(
                os.fdopen(wire_out, "wb", closefd=False), encoding="utf-8", newline="\n"
            ),
        )
    finally:
        sys.stdout.flush()
        os.dup2(wire_in, 0)
        os.dup2(wire_out, 1)


def protocol_error(code: int, message: str) -> Exception:
    """Build the SDK's JSON-RPC error exception (``MCPError`` / ``McpError``)."""
    import mcp.shared.exceptions as sdk

    if sdk_is_v2():
        error: Exception = sdk.MCPError(code, message)
        return error
    from mcp.types import ErrorData

    legacy: Exception = sdk.McpError(ErrorData(code=code, message=message))  # type: ignore[attr-defined,unused-ignore]
    return legacy
