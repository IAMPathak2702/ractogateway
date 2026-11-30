"""RactoGateway evaluation — RAG, retrieval, ingestion, agent and LLM-output evals.

Every family shares one core:

* :class:`GoldenDataset` — load a golden set from a file path (JSON, JSONL, CSV,
  TSV, YAML, XLSX, Parquet, Markdown, TXT, BEIR dir), a raw string, records or a
  DataFrame.  Field aliases from Ragas / DeepEval / TruLens / LangSmith / MLflow
  are mapped automatically.
* :class:`BaseMetric` → :class:`MetricResult` (score in ``[0, 1]``, ``None`` =
  undefined, never silently 0).
* :func:`evaluate` / :func:`aevaluate` → :class:`EvaluationReport` with bootstrap
  confidence intervals, Wilson pass-rate intervals and paired run comparison.
* :class:`LLMJudge` — LLM-as-judge over any RactoGateway kit or a callable.

Families (lazy-loaded)::

    from ractogateway.evaluation import rag_evaluation        # faithfulness, context P/R
    from ractogateway.evaluation import retrieval_evaluation  # hit@k, recall@k, MRR, nDCG
    from ractogateway.evaluation import ingestion_evaluation  # parsing / chunking / embeddings
    from ractogateway.evaluation import agent_evaluation      # tool calls, trajectories
    from ractogateway.evaluation import llm_evaluation        # G-Eval, rubrics, pairwise, safety
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from ractogateway.evaluation import _stats as stats
from ractogateway.evaluation._base import BaseMetric, MetricResult
from ractogateway.evaluation._dataset import (
    FIELD_ALIASES,
    GoldenDataset,
    GoldenSample,
    normalise_record,
)
from ractogateway.evaluation._errors import DatasetError, EvaluationError, JudgeError
from ractogateway.evaluation._judge import LLMJudge, as_embed_fn, extract_json
from ractogateway.evaluation._report import EvaluationReport, MetricSummary, SampleEvaluation
from ractogateway.evaluation._runner import aevaluate, evaluate

_SUBMODULES = {
    "rag": "ractogateway.evaluation.rag",
    "retrieval": "ractogateway.evaluation.retrieval",
    "ingestion": "ractogateway.evaluation.ingestion",
    "agent": "ractogateway.evaluation.agent",
    "llm": "ractogateway.evaluation.llm",
    # descriptive aliases
    "rag_evaluation": "ractogateway.evaluation.rag",
    "retrieval_evaluation": "ractogateway.evaluation.retrieval",
    "ingestion_evaluation": "ractogateway.evaluation.ingestion",
    "agent_evaluation": "ractogateway.evaluation.agent",
    "llm_evaluation": "ractogateway.evaluation.llm",
    "ai_evaluation": "ractogateway.evaluation.llm",
}

__all__ = [
    "FIELD_ALIASES",
    "BaseMetric",
    "DatasetError",
    "EvaluationError",
    "EvaluationReport",
    "GoldenDataset",
    "GoldenSample",
    "JudgeError",
    "LLMJudge",
    "MetricResult",
    "MetricSummary",
    "SampleEvaluation",
    "aevaluate",
    "as_embed_fn",
    "evaluate",
    "extract_json",
    "normalise_record",
    "stats",
    # lazy submodules
    "agent",
    "agent_evaluation",
    "ai_evaluation",
    "ingestion",
    "ingestion_evaluation",
    "llm",
    "llm_evaluation",
    "rag",
    "rag_evaluation",
    "retrieval",
    "retrieval_evaluation",
]


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        module = import_module(_SUBMODULES[name])
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
