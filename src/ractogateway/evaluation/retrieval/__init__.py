"""Retrieval evaluation: deterministic ranked metrics + a retriever runner.

Metrics compare ``retrieved_context_ids`` with ``reference_context_ids`` /
graded ``relevance`` and fall back to matching ``retrieved_contexts`` against
``reference_contexts`` by text.  Queries without relevant gold score ``None``.

Examples
--------
>>> from ractogateway.evaluation.retrieval import RetrieverEvaluator, compare_retrievers
>>> report = RetrieverEvaluator(rag.retrieve, ks=[1, 3, 5, 10]).run("golden.jsonl")
>>> report.summary()["ndcg@10"].mean, report.metadata["latency_ms"]["p95"]
>>> cmp = compare_retrievers({"bm25": idx, "dense": rag}, "golden.jsonl")
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.evaluation.retrieval._evaluator import (
        RetrieverComparison,
        RetrieverEvaluator,
        acompare_retrievers,
        compare_retrievers,
        normalise_hit,
        percentile,
    )
    from ractogateway.evaluation.retrieval._llm import LLMContextRelevance
    from ractogateway.evaluation.retrieval._matching import Ranking, build_ranking
    from ractogateway.evaluation.retrieval._metrics import (
        MAP,
        MRR,
        NDCG,
        RETRIEVAL_METRICS,
        F1AtK,
        HitRate,
        PrecisionAtK,
        RecallAtK,
        RetrievalMetric,
        RPrecision,
        average_precision_at_k,
        dcg,
        hit_rate,
        ndcg_at_k,
        precision_at_k,
        r_precision,
        recall_at_k,
        reciprocal_rank,
    )
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.evaluation.retrieval._evaluator": (
                "RetrieverComparison",
                "RetrieverEvaluator",
                "acompare_retrievers",
                "compare_retrievers",
                "normalise_hit",
                "percentile",
            ),
            "ractogateway.evaluation.retrieval._llm": ("LLMContextRelevance",),
            "ractogateway.evaluation.retrieval._matching": ("Ranking", "build_ranking"),
            "ractogateway.evaluation.retrieval._metrics": (
                "MAP",
                "MRR",
                "NDCG",
                "RETRIEVAL_METRICS",
                "F1AtK",
                "HitRate",
                "PrecisionAtK",
                "RecallAtK",
                "RetrievalMetric",
                "RPrecision",
                "average_precision_at_k",
                "dcg",
                "hit_rate",
                "ndcg_at_k",
                "precision_at_k",
                "r_precision",
                "recall_at_k",
                "reciprocal_rank",
            ),
        },
    )


__all__ = [
    "MAP",
    "MRR",
    "NDCG",
    "RETRIEVAL_METRICS",
    "F1AtK",
    "HitRate",
    "LLMContextRelevance",
    "PrecisionAtK",
    "RPrecision",
    "Ranking",
    "RecallAtK",
    "RetrievalMetric",
    "RetrieverComparison",
    "RetrieverEvaluator",
    "acompare_retrievers",
    "average_precision_at_k",
    "build_ranking",
    "compare_retrievers",
    "dcg",
    "hit_rate",
    "ndcg_at_k",
    "normalise_hit",
    "percentile",
    "precision_at_k",
    "r_precision",
    "recall_at_k",
    "reciprocal_rank",
]
