"""ractogateway.gateway — Unified Gateway Runner.

Orchestrates prompt compilation, adapter selection, tool injection, and
response standardization into a single high-level interface.
"""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.gateway.runner import Gateway
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {"ractogateway.gateway.runner": ("Gateway",)},
    )


__all__ = ["Gateway"]
