"""List Classifier Pipeline — natural-language query → best-matching list item(s)."""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.pipelines.list_classifier._models import (
        AuditEntry,
        ClassifierRateLimitExceededError,
        ClassifierResult,
        ClassifierUsage,
    )
    from ractogateway.pipelines.list_classifier.pipeline import (
        AsyncListClassifierPipeline,
        ListClassifierPipeline,
    )
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.pipelines.list_classifier._models": (
                "AuditEntry",
                "ClassifierRateLimitExceededError",
                "ClassifierResult",
                "ClassifierUsage",
            ),
            "ractogateway.pipelines.list_classifier.pipeline": (
                "AsyncListClassifierPipeline",
                "ListClassifierPipeline",
            ),
        },
    )


__all__ = [
    "AsyncListClassifierPipeline",
    "AuditEntry",
    "ClassifierRateLimitExceededError",
    "ClassifierResult",
    "ClassifierUsage",
    "ListClassifierPipeline",
]
