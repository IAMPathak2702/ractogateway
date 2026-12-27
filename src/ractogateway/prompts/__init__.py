"""ractogateway.prompts — RACTO Prompt Engine.

Provides the ``RactoPrompt`` Pydantic model that enforces structured prompt
definition via the RACTO principle (Role, Aim, Constraints, Tone, Output)
and compiles it into an optimized, anti-hallucination system prompt.
"""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.prompts.engine import PromptLockedError, RactoFile, RactoPrompt
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {"ractogateway.prompts.engine": ("PromptLockedError", "RactoFile", "RactoPrompt")},
    )


__all__ = ["PromptLockedError", "RactoFile", "RactoPrompt"]
