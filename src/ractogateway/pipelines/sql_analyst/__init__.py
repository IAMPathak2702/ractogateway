"""SQL Analyst Pipeline — natural-language to SQL + pandas + answer + chart."""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.pipelines.sql_analyst._guard import ReadOnlySQLGuard
    from ractogateway.pipelines.sql_analyst._models import (
        PipelineUsage,
        RateLimitExceededError,
        ReadOnlyViolationError,
        SQLAnalystResult,
    )
    from ractogateway.pipelines.sql_analyst._schema import clear_schema_cache
    from ractogateway.pipelines.sql_analyst._viz import ChartSpec
    from ractogateway.pipelines.sql_analyst.pipeline import (
        AsyncSQLAnalystPipeline,
        SQLAnalystPipeline,
    )
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.pipelines.sql_analyst._guard": ("ReadOnlySQLGuard",),
            "ractogateway.pipelines.sql_analyst._models": (
                "PipelineUsage",
                "RateLimitExceededError",
                "ReadOnlyViolationError",
                "SQLAnalystResult",
            ),
            "ractogateway.pipelines.sql_analyst._schema": ("clear_schema_cache",),
            "ractogateway.pipelines.sql_analyst._viz": ("ChartSpec",),
            "ractogateway.pipelines.sql_analyst.pipeline": (
                "AsyncSQLAnalystPipeline",
                "SQLAnalystPipeline",
            ),
        },
    )


__all__ = [
    "AsyncSQLAnalystPipeline",
    "ChartSpec",
    "PipelineUsage",
    "RateLimitExceededError",
    "ReadOnlySQLGuard",
    "ReadOnlyViolationError",
    "SQLAnalystPipeline",
    "SQLAnalystResult",
    "clear_schema_cache",
]
