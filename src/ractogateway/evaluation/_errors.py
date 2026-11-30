"""Evaluation errors."""

from __future__ import annotations

from ractogateway.exceptions import RactoGatewayError


class EvaluationError(RactoGatewayError):
    """Base class for evaluation errors."""


class DatasetError(EvaluationError, ValueError):
    """The golden dataset could not be parsed or a sample lacks required fields."""


class JudgeError(EvaluationError):
    """The LLM judge returned an unusable answer after all retries."""
