"""Optional steps: a failure is logged and the work goes on."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def best_effort(what: str, log: logging.Logger, level: int = logging.WARNING) -> Iterator[None]:
    """Run an optional step (cache, memory, audit, hint); log a failure and carry on.

    Assign the fallback value before the ``with`` block.
    """
    try:
        yield
    except Exception as exc:  # optional step: logged, never fatal
        log.log(level, "%s failed: %s", what, exc, exc_info=log.isEnabledFor(logging.DEBUG))
