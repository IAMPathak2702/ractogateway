"""Deprecation helpers (see ``docs/guide/versioning.md``).

Policy in short: a public name or argument is deprecated in a minor release,
keeps working with a :class:`RactoGatewayDeprecationWarning` for at least two
further minor releases (and at least 90 days), and is removed only in the
release named in the warning.  Every deprecation is listed in CHANGELOG.md
under **Deprecated**.

The warning class subclasses :class:`DeprecationWarning`, so it is shown in
tests and in ``__main__`` code by default and can be filtered on its own::

    import warnings
    from ractogateway import RactoGatewayDeprecationWarning

    warnings.simplefilter("error", RactoGatewayDeprecationWarning)  # in CI
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

__all__ = ["RactoGatewayDeprecationWarning", "deprecated", "warn_deprecated"]


class RactoGatewayDeprecationWarning(DeprecationWarning):
    """A RactoGateway API that still works but will be removed in a named release."""


def _message(name: str, since: str, removed_in: str, alternative: str | None) -> str:
    text = f"{name} is deprecated since {since} and will be removed in {removed_in}."
    if alternative:
        text += f" Use {alternative} instead."
    return text


def warn_deprecated(
    name: str,
    *,
    since: str,
    removed_in: str,
    alternative: str | None = None,
    stacklevel: int = 3,
) -> None:
    """Emit one :class:`RactoGatewayDeprecationWarning` pointing at the caller."""
    warnings.warn(
        _message(name, since, removed_in, alternative),
        RactoGatewayDeprecationWarning,
        stacklevel=stacklevel,
    )


def deprecated(*, since: str, removed_in: str, alternative: str | None = None) -> Callable[[F], F]:
    """Decorator form of :func:`warn_deprecated` for functions and methods."""

    def decorate(fn: F) -> F:
        name = f"{fn.__qualname__}()"

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            warn_deprecated(name, since=since, removed_in=removed_in, alternative=alternative)
            return fn(*args, **kwargs)

        note = f"\n\n.. deprecated:: {since}\n   {_message(name, since, removed_in, alternative)}"
        wrapper.__doc__ = (fn.__doc__ or "") + note
        return wrapper  # type: ignore[return-value]

    return decorate
