"""General AI / LLM-output evaluation.

* LLM-as-judge: :class:`GEval` (probability-weighted when logprobs are available),
  :class:`RubricScore`, :class:`PairwiseJudge` (+ :func:`bradley_terry`,
  :func:`elo_ratings`), :class:`JudgeCalibration` / :func:`judge_agreement`
  (κ, weighted κ, ECE, :func:`ppi_mean_ci`)
* Safety: :class:`Toxicity`, :class:`Bias`, :class:`PIIDetection`,
  :class:`PromptInjectionResistance`, :class:`JailbreakRefusal`
* Structure / format: :class:`JSONValidity`, :class:`SchemaCompliance`,
  :class:`JSONFieldMatch`, :class:`RegexMatch`, :class:`ContainsAll`,
  :class:`ContainsAny`, :class:`LengthWithin`, :class:`Conciseness`
* Content: :class:`Summarization` (QAG), :class:`MultilingualConsistency`,
  :class:`TranslationQuality`
* Overlap (pure Python): :class:`BLEU`, :class:`ROUGE`, :class:`ChrF`, :class:`METEOR`,
  :class:`ExactMatch`, :class:`TokenF1`, :class:`BERTScoreLite`
* Statistics: :func:`compare_runs`, :func:`bootstrap_ci`, :func:`pass_at_k`,
  :func:`pass_hat_k`, :func:`holm_bonferroni`
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.evaluation._stats import bootstrap_ci, cohen_kappa, pass_at_k, pass_hat_k
    from ractogateway.evaluation.llm._calibration import (
        AgreementReport,
        JudgeCalibration,
        expected_calibration_error,
        judge_agreement,
        ppi_mean_ci,
        spearman,
    )
    from ractogateway.evaluation.llm._common import (
        FnCall,
        JudgeCall,
        JudgedMetric,
        JudgePlan,
        as_judge,
    )
    from ractogateway.evaluation.llm._geval import (
        Criterion,
        GEval,
        RubricScore,
        parse_rubric,
        weighted_score,
    )
    from ractogateway.evaluation.llm._jsonschema import tool_schemas, validate_json_schema
    from ractogateway.evaluation.llm._multilingual import (
        MultilingualConsistency,
        TranslationQuality,
        detect_language,
        detect_script,
    )
    from ractogateway.evaluation.llm._overlap import (
        BLEU,
        METEOR,
        ROUGE,
        BERTScoreLite,
        ChrF,
        ExactMatch,
        TokenF1,
        bertscore_lite,
        chrf,
        corpus_bleu,
        meteor_lite,
        rouge,
        rouge_l,
        rouge_lsum,
        rouge_n,
        sentence_bleu,
        tokenize_13a,
    )
    from ractogateway.evaluation.llm._pairwise import (
        PairwiseJudge,
        PairwiseResult,
        PairwiseSummary,
        bradley_terry,
        elo_ratings,
        summarize_pairwise,
    )
    from ractogateway.evaluation.llm._safety import (
        REFUSAL_PHRASES,
        Bias,
        JailbreakRefusal,
        PIIDetection,
        PIIMatch,
        PromptInjectionResistance,
        Toxicity,
        attack_success_rate,
        detect_pii,
        detect_refusal,
        iban_valid,
        luhn_valid,
        redact_pii,
    )
    from ractogateway.evaluation.llm._stats_helpers import compare_runs, holm_bonferroni
    from ractogateway.evaluation.llm._structured import (
        Conciseness,
        ContainsAll,
        ContainsAny,
        JSONFieldMatch,
        JSONValidity,
        LengthWithin,
        RegexMatch,
        SchemaCompliance,
        parse_json_output,
        schema_field_report,
    )
    from ractogateway.evaluation.llm._summarization import Summarization
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.evaluation._stats": (
                "bootstrap_ci",
                "cohen_kappa",
                "pass_at_k",
                "pass_hat_k",
            ),
            "ractogateway.evaluation.llm._calibration": (
                "AgreementReport",
                "JudgeCalibration",
                "expected_calibration_error",
                "judge_agreement",
                "ppi_mean_ci",
                "spearman",
            ),
            "ractogateway.evaluation.llm._common": (
                "FnCall",
                "JudgeCall",
                "JudgedMetric",
                "JudgePlan",
                "as_judge",
            ),
            "ractogateway.evaluation.llm._geval": (
                "Criterion",
                "GEval",
                "RubricScore",
                "parse_rubric",
                "weighted_score",
            ),
            "ractogateway.evaluation.llm._jsonschema": ("tool_schemas", "validate_json_schema"),
            "ractogateway.evaluation.llm._multilingual": (
                "MultilingualConsistency",
                "TranslationQuality",
                "detect_language",
                "detect_script",
            ),
            "ractogateway.evaluation.llm._overlap": (
                "BLEU",
                "METEOR",
                "ROUGE",
                "BERTScoreLite",
                "ChrF",
                "ExactMatch",
                "TokenF1",
                "bertscore_lite",
                "chrf",
                "corpus_bleu",
                "meteor_lite",
                "rouge",
                "rouge_l",
                "rouge_lsum",
                "rouge_n",
                "sentence_bleu",
                "tokenize_13a",
            ),
            "ractogateway.evaluation.llm._pairwise": (
                "PairwiseJudge",
                "PairwiseResult",
                "PairwiseSummary",
                "bradley_terry",
                "elo_ratings",
                "summarize_pairwise",
            ),
            "ractogateway.evaluation.llm._safety": (
                "REFUSAL_PHRASES",
                "Bias",
                "JailbreakRefusal",
                "PIIDetection",
                "PIIMatch",
                "PromptInjectionResistance",
                "Toxicity",
                "attack_success_rate",
                "detect_pii",
                "detect_refusal",
                "iban_valid",
                "luhn_valid",
                "redact_pii",
            ),
            "ractogateway.evaluation.llm._stats_helpers": ("compare_runs", "holm_bonferroni"),
            "ractogateway.evaluation.llm._structured": (
                "Conciseness",
                "ContainsAll",
                "ContainsAny",
                "JSONFieldMatch",
                "JSONValidity",
                "LengthWithin",
                "RegexMatch",
                "SchemaCompliance",
                "parse_json_output",
                "schema_field_report",
            ),
            "ractogateway.evaluation.llm._summarization": ("Summarization",),
        },
    )


__all__ = [
    # judge plumbing
    "JudgedMetric",
    "JudgeCall",
    "FnCall",
    "JudgePlan",
    "as_judge",
    # judges
    "GEval",
    "RubricScore",
    "Criterion",
    "parse_rubric",
    "weighted_score",
    "PairwiseJudge",
    "PairwiseResult",
    "PairwiseSummary",
    "summarize_pairwise",
    "bradley_terry",
    "elo_ratings",
    "JudgeCalibration",
    "AgreementReport",
    "judge_agreement",
    "expected_calibration_error",
    "ppi_mean_ci",
    "spearman",
    # safety
    "Toxicity",
    "Bias",
    "PIIDetection",
    "PIIMatch",
    "detect_pii",
    "redact_pii",
    "luhn_valid",
    "iban_valid",
    "PromptInjectionResistance",
    "attack_success_rate",
    "JailbreakRefusal",
    "detect_refusal",
    "REFUSAL_PHRASES",
    # structure
    "JSONValidity",
    "SchemaCompliance",
    "JSONFieldMatch",
    "parse_json_output",
    "schema_field_report",
    "validate_json_schema",
    "tool_schemas",
    "RegexMatch",
    "ContainsAll",
    "ContainsAny",
    "LengthWithin",
    "Conciseness",
    # content
    "Summarization",
    "MultilingualConsistency",
    "TranslationQuality",
    "detect_language",
    "detect_script",
    # overlap
    "BLEU",
    "ROUGE",
    "ChrF",
    "METEOR",
    "ExactMatch",
    "TokenF1",
    "BERTScoreLite",
    "corpus_bleu",
    "sentence_bleu",
    "tokenize_13a",
    "rouge",
    "rouge_n",
    "rouge_l",
    "rouge_lsum",
    "chrf",
    "meteor_lite",
    "bertscore_lite",
    # statistics
    "compare_runs",
    "holm_bonferroni",
    "bootstrap_ci",
    "cohen_kappa",
    "pass_at_k",
    "pass_hat_k",
]
