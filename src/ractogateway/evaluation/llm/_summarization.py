"""DeepEval-style QAG summarization metric: ``score = min(alignment, coverage)``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._errors import DatasetError
from ractogateway.evaluation._judge import LLMJudge
from ractogateway.evaluation.llm._common import (
    JudgeCall,
    JudgedMetric,
    JudgePlan,
    list_of_strings,
)

_ANSWERS = {"yes", "no", "idk"}


def _answers(n: int) -> Any:
    def check(data: Any) -> list[str]:
        items = data.get("answers") if isinstance(data, dict) else data
        if not isinstance(items, list) or len(items) != n:
            raise ValueError(f"Expected {n} answers")
        out = [str(a).strip().lower() for a in items]
        if any(a not in _ANSWERS for a in out):
            raise ValueError("Answers must be yes / no / idk")
        return out

    return check


class Summarization(JudgedMetric):
    """QAG summarization (DeepEval ``SummarizationMetric``).

    * **alignment** — claims extracted from the summary are checked against truths
      extracted from the source: ``#non-contradicted / #claims``
    * **coverage** — ``n`` closed yes/no assessment questions (generated from the source
      or given via ``assessment_questions`` / ``metadata["assessment_questions"]``) are
      answered from the source and from the summary (``idk`` allowed):
      ``#(summary answer == source answer) / n``
    * ``score = min(alignment, coverage)`` (of the components that are defined)

    The source text is ``metadata["source"]``, else ``user_input``, else the joined
    ``retrieved_contexts``; the summary is ``response``.
    """

    name = "summarization"

    def __init__(
        self,
        llm: Any,
        *,
        n_questions: int = 5,
        assessment_questions: Sequence[str] | None = None,
        truths_extraction_limit: int | None = None,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(llm, threshold=threshold)
        self.n_questions = n_questions
        self.assessment_questions = list(assessment_questions) if assessment_questions else None
        self.truths_limit = truths_extraction_limit

    @staticmethod
    def _source(sample: GoldenSample) -> str:
        src = sample.metadata.get("source") or sample.user_input
        if not src and sample.retrieved_contexts:
            src = "\n\n".join(sample.retrieved_contexts)
        if not src:
            raise DatasetError("Summarization needs the source text (metadata['source'] / input)")
        return str(src)

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        source = self._source(sample)
        summary = sample.response or ""
        limit = f" (at most {self.truths_limit})" if self.truths_limit else ""
        truths = yield JudgeCall(
            LLMJudge.build_prompt(
                f"Extract the factual truths stated in the source text{limit}, one short "
                "self-contained statement each.",
                {"Source": source},
                '{"truths": ["...", "..."]}',
            ),
            list_of_strings("truths"),
        )
        claims = yield JudgeCall(
            LLMJudge.build_prompt(
                "Extract every factual claim made in the summary, one short self-contained "
                "statement each.",
                {"Summary": summary},
                '{"claims": ["...", "..."]}',
            ),
            list_of_strings("claims"),
        )
        alignment: float | None = None
        contradicted: list[str] = []
        if claims:
            n_claims = len(claims)
            verdicts = yield JudgeCall(
                LLMJudge.build_prompt(
                    "For each claim decide against the truths: 'yes' (supported), 'no' "
                    "(contradicted) or 'idk' (not mentioned). Return one verdict per claim, "
                    "in order.",
                    {"Truths": truths, "Claims": claims},
                    '{"answers": ["yes" | "no" | "idk", ...]}',
                ),
                _answers(n_claims),
            )
            contradicted = [c for c, v in zip(claims, verdicts, strict=True) if v == "no"]
            alignment = (n_claims - len(contradicted)) / n_claims

        questions = self.assessment_questions or list(
            sample.metadata.get("assessment_questions") or []
        )
        if not questions:
            questions = yield JudgeCall(
                LLMJudge.build_prompt(
                    f"Write {self.n_questions} closed-ended yes/no questions about the key "
                    "information in the source text. Each question's answer according to the "
                    "source must be 'yes'.",
                    {"Source": source},
                    '{"questions": ["...", "..."]}',
                ),
                list_of_strings("questions"),
            )
        coverage: float | None = None
        mismatched: list[str] = []
        if questions:
            n_q = len(questions)
            src_answers = yield JudgeCall(
                LLMJudge.build_prompt(
                    "Answer each question using ONLY the text: 'yes', 'no', or 'idk' if the "
                    "text does not say. One answer per question, in order.",
                    {"Text": source, "Questions": questions},
                    '{"answers": ["yes" | "no" | "idk", ...]}',
                ),
                _answers(n_q),
            )
            sum_answers = yield JudgeCall(
                LLMJudge.build_prompt(
                    "Answer each question using ONLY the text: 'yes', 'no', or 'idk' if the "
                    "text does not say. One answer per question, in order.",
                    {"Text": summary, "Questions": questions},
                    '{"answers": ["yes" | "no" | "idk", ...]}',
                ),
                _answers(n_q),
            )
            mismatched = [
                q for q, a, b in zip(questions, src_answers, sum_answers, strict=True) if a != b
            ]
            coverage = (n_q - len(mismatched)) / n_q
        parts = [v for v in (alignment, coverage) if v is not None]
        score = min(parts) if parts else None
        return self.result(
            score,
            reason=f"alignment={alignment}, coverage={coverage}",
            alignment=alignment,
            coverage=coverage,
            contradicted_claims=contradicted,
            uncovered_questions=mismatched,
            compression_ratio=len(summary) / len(source) if source else None,
        )
