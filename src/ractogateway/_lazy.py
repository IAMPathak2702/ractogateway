"""On-demand package exports, so that parallel first imports cannot deadlock.

Python locks ``pkg.sub`` before it imports the parent ``pkg``.  If ``pkg``'s
``__init__`` imports ``pkg.sub`` itself, a thread importing ``pkg.sub`` and a
thread importing ``pkg`` wait for each other, and Python raises
``_DeadlockError`` in one of them.  A package ``__init__`` must therefore not
import its own submodules at module level.  It declares them instead::

    if TYPE_CHECKING:
        from ractogateway.cache.exact_cache import ExactMatchCache
    else:
        __getattr__, __dir__ = lazy_exports(
            __name__, {"ractogateway.cache.exact_cache": ("ExactMatchCache",)}
        )

Type checkers read the first branch.  ``tests/test_lazy_imports.py`` checks that
both branches agree and that no package imports its own submodules eagerly.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Any

__all__ = ["KIT_EXPORTS", "lazy_exports"]

#: Exports that every provider kit has in common.
KIT_EXPORTS: Mapping[str, tuple[str, ...]] = {
    "ractogateway._models.chat": ("ChatConfig", "Message", "MessageRole"),
    "ractogateway._models.stream": ("StreamChunk", "StreamDelta"),
    "ractogateway.adapters.base": ("FinishReason", "LLMResponse", "ToolCallResult"),
    "ractogateway.cache.exact_cache": ("ExactMatchCache",),
    "ractogateway.cache.semantic_cache": ("SemanticCache",),
    "ractogateway.routing._models": ("RoutingTier",),
    "ractogateway.routing.router": ("CostAwareRouter",),
    "ractogateway.truncation._models": ("TruncationConfig",),
    "ractogateway.truncation.truncator": ("TokenTruncator",),
}


def lazy_exports(
    package: str,
    exports: Mapping[str, tuple[str, ...]],
    *,
    modules: Mapping[str, str] | None = None,
    aliases: Mapping[str, str] | None = None,
    shared: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Return the ``(__getattr__, __dir__)`` pair for *package*.

    Parameters
    ----------
    package:
        ``__name__`` of the calling package.
    exports:
        ``{module: names}``: the names re-exported from each module.
    modules:
        ``{attribute: module}``: attributes that are modules themselves.
    aliases:
        ``{alias: name}``: second names for exported objects.
    shared:
        More *exports*, from a table used by several packages.
    """
    exports = {**(shared or {}), **exports}
    sources = {name: module for module, listed in exports.items() for name in listed}
    submodules = dict(modules or {})
    prefix = f"{package}."
    for module in exports:
        # ``pkg.sub`` stays reachable as an attribute after ``import pkg``.
        child = module.removeprefix(prefix).partition(".")[0]
        if module.startswith(prefix) and child not in sources:
            submodules.setdefault(child, prefix + child)
    renamed = dict(aliases or {})

    def resolve(name: str) -> Any:
        target = renamed.get(name, name)
        if target in sources:
            value = getattr(import_module(sources[target]), target)
        elif target in submodules:
            value = import_module(submodules[target])
        else:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        setattr(sys.modules[package], name, value)
        return value

    def names() -> list[str]:
        return sorted({*vars(sys.modules[package]), *sources, *submodules, *renamed})

    return resolve, names
