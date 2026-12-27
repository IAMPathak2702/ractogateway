"""RactoGateway fine-tuning module.

Provides a production-grade multimodal training pipeline for OpenAI,
Google Gemini, and Anthropic Claude.

Quick start::

    from ractogateway.finetune import (
        RactoDataset,
        RactoTrainingExample,
        RactoTrainingMessage,
        OpenAIFineTuner,
        GeminiFineTuner,
        AnthropicFineTuner,
    )
"""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.finetune.anthropic_tuner import AnthropicFineTuner
    from ractogateway.finetune.dataset import (
        RactoDataset,
        RactoTrainingExample,
        RactoTrainingMessage,
    )
    from ractogateway.finetune.gemini_tuner import GeminiFineTuner
    from ractogateway.finetune.openai_tuner import OpenAIFineTuner
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.finetune.anthropic_tuner": ("AnthropicFineTuner",),
            "ractogateway.finetune.dataset": (
                "RactoDataset",
                "RactoTrainingExample",
                "RactoTrainingMessage",
            ),
            "ractogateway.finetune.gemini_tuner": ("GeminiFineTuner",),
            "ractogateway.finetune.openai_tuner": ("OpenAIFineTuner",),
        },
    )


__all__ = [
    "AnthropicFineTuner",
    "GeminiFineTuner",
    "OpenAIFineTuner",
    "RactoDataset",
    "RactoTrainingExample",
    "RactoTrainingMessage",
]
