"""ractogateway.tools — Tool Registry & Schema Builder.

Provides a ``ToolRegistry`` that accepts standard Python functions (via a
``@tool`` decorator) or Pydantic models and translates them into
provider-specific tool/function-calling schemas.
"""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.tools.registry import ToolArgumentError, ToolRegistry, ToolSchema, tool
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.tools.registry": (
                "ToolArgumentError",
                "ToolRegistry",
                "ToolSchema",
                "tool",
            )
        },
    )


__all__ = ["ToolArgumentError", "ToolRegistry", "ToolSchema", "tool"]
