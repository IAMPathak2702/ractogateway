"""LLM-judged generation metrics: faithfulness, relevancy, groundedness, correctness."""

from __future__ import annotations

import re
from collections.abc import Generator, Sequence
from typing import Any

from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._judge import LLMJudge
from ractogateway.evaluation._text import split_sentences, tokens
from ractogateway.evaluation.rag._flow import Ask, Embed, Flow, FlowMetric, Step, cosine, need
from ractogateway.evaluation.rag._prompts import (
    _as_list,
    clamp,
    join_contexts,
    nli_ask,
    statements_ask,
    to_binary,
    to_number,
    to_ternary,
    v_scores,
    v_single,
    v_strings,
    v_verdicts,
)

_GREETING = re.compile(
    r"^(hi|hello|hey|thanks|thank you|sure|certainly|of course|great question|"
    r"i hope this helps|hope this helps|let me know)\b",
    re.IGNORECASE,
)
_CITATION = re.compile(r"\[([^\[\]]{1,80})\]")


def is_trivial(sentence: str) -> bool:
    """Greetings, questions and fragments that need no grounding / citation."""
    text = _CITATION.sub("", sentence).strip()
    if not text or text.endswith(("?", "？")):
        return True
    words = tokens(text)
    if _GREETING.match(text) and len(words) <= 6:
        return True
    if len(words) < 2 and not any(ch.isdigit() for ch in text):
        return len(text) < 4
    return False


ClaimFlow = Generator[Step, Any, list[str]]


def extract_claims(text: str, question: str | None, atomicity: str = "high") -> ClaimFlow:
    """Sub-flow: decompose *text* into claims (no judge call for empty text)."""
    if not text or not text.strip():
        return []
    claims: list[str] = yield statements_ask(text, question, atomicity=atomicity)
    return claims


def extract_claims_many(
    texts: Sequence[str | None], question: str | None, atomicity: str = "high"
) -> Generator[Step, Any, list[list[str]]]:
    """Sub-flow: decompose several texts concurrently (empty texts -> ``[]``)."""
    idx = [i for i, t in enumerate(texts) if t and t.strip()]
    replies: list[list[str]] = yield [
        statements_ask(texts[i] or "", question, atomicity=atomicity) for i in idx
    ]
    out: list[list[str]] = [[] for _ in texts]
    for i, claims in zip(idx, replies, strict=True):
        out[i] = claims
    return out


def entailment(premise: str, claims: Sequence[str]) -> Generator[Step, Any, list[int]]:
    """Sub-flow: binary entailment of every claim by *premise* (empty premise -> all 0)."""
    if not claims:
        return []
    if not premise.strip():
        return [0] * len(claims)
    verdicts: list[int] = yield nli_ask(premise, claims)
    return verdicts


# ═════════════════════════════════════════════════════════════════════════
class Faithfulness(FlowMetric):
    """Ragas faithfulness: share of response claims inferable from the contexts.

    ``mode="strict"`` (Ragas): only supported claims count.  ``mode="lenient"``
    (DeepEval): claims count unless contradicted (``idk`` passes);
    ``penalize_ambiguous=True`` makes ``idk`` fail again.  Zero claims -> ``None``.
    Empty contexts -> every verdict 0, score 0.
    """

    name = "faithfulness"
    required_fields = ()

    def __init__(
        self,
        llm: Any = None,
        *,
        mode: str = "strict",
        penalize_ambiguous: bool = False,
        atomicity: str = "high",
        threshold: float | None = 0.5,
        max_context_chars: int | None = 6000,
        max_retries: int = 2,
    ) -> None:
        super().__init__(
            llm, threshold=threshold, max_context_chars=max_context_chars, max_retries=max_retries
        )
        if mode not in ("strict", "lenient"):
            raise ValueError("mode must be 'strict' or 'lenient'")
        self.mode = mode
        self.penalize_ambiguous = penalize_ambiguous
        self.atomicity = atomicity

    def _flow(self, sample: GoldenSample) -> Flow:
        response: str = need(sample, "response")
        contexts = self.contexts(need(sample, "retrieved_contexts"))
        claims = yield from extract_claims(response, sample.user_input, self.atomicity)
        if not claims:
            return self.result(None, reason="Response has no claims; faithfulness undefined.")
        if not contexts:
            return self.result(
                0.0, reason="No retrieved contexts: no claim can be supported.", claims=claims
            )
        verdicts: list[Any] = yield nli_ask(
            join_contexts(contexts), claims, lenient=self.mode == "lenient"
        )
        if self.mode == "strict":
            ok = [bool(v) for v in verdicts]
        elif self.penalize_ambiguous:
            ok = [v == "yes" for v in verdicts]
        else:
            ok = [v != "no" for v in verdicts]
        unsupported = [c for c, k in zip(claims, ok, strict=True) if not k]
        return self.result(
            sum(ok) / len(claims),
            reason=f"{sum(ok)}/{len(claims)} claims supported by the contexts.",
            claims=claims,
            verdicts=verdicts,
            unsupported_claims=unsupported,
        )


# ═════════════════════════════════════════════════════════════════════════
def _v_questions(data: Any) -> list[tuple[str, int]]:
    items = _as_list(data) if not (isinstance(data, dict) and "question" in data) else [data]
    out: list[tuple[str, int]] = []
    for item in items:
        if isinstance(item, str):
            out.append((item, 0))
        elif isinstance(item, dict) and isinstance(item.get("question"), str):
            out.append((item["question"], to_binary(item.get("noncommittal", 0))))
    out = [(q.strip(), f) for q, f in out if q.strip()]
    if not out:
        raise ValueError("No generated questions")
    return out


class AnswerRelevancy(FlowMetric):
    """Ragas answer (response) relevancy.

    ``mode="embedding"`` (default when an embedder is given): the judge writes
    ``strictness`` questions the response answers, each flagged noncommittal;
    ``AR = mean_i cos(E(q_i), E(user_input)) x 1[not all(noncommittal)]``
    (``noncommittal_gate="any"`` reproduces older Ragas).  Clamped to >= 0.

    ``mode="statement"`` (DeepEval, no embedder): ``#(yes|idk) / #statements``.
    Empty response -> 0.  Embedding failure -> ``None`` with ``error``.
    """

    name = "answer_relevancy"
    required_fields = ("user_input",)

    def __init__(
        self,
        llm: Any = None,
        *,
        embedder: Any = None,
        strictness: int = 3,
        mode: str | None = None,
        noncommittal_gate: str = "all",
        threshold: float | None = 0.5,
        max_retries: int = 2,
    ) -> None:
        super().__init__(llm, embedder=embedder, threshold=threshold, max_retries=max_retries)
        self.strictness = max(1, strictness)
        self.mode = mode or ("embedding" if embedder is not None else "statement")
        if self.mode not in ("embedding", "statement"):
            raise ValueError("mode must be 'embedding' or 'statement'")
        if self.mode == "embedding" and embedder is None:
            raise ValueError("mode='embedding' needs an embedder")
        if noncommittal_gate not in ("all", "any"):
            raise ValueError("noncommittal_gate must be 'all' or 'any'")
        self.noncommittal_gate = noncommittal_gate

    def _flow(self, sample: GoldenSample) -> Flow:
        question: str = need(sample, "user_input")
        response: str = need(sample, "response")
        if not response.strip():
            return self.result(0.0, reason="Empty response.")
        if self.mode == "statement":
            return (yield from self._statement_flow(question, response))
        prompt = LLMJudge.build_prompt(
            f"Generate {self.strictness} different questions that the given answer answers, "
            "in the answer's language. Also identify whether the answer is noncommittal: "
            "noncommittal = 1 if the answer is evasive, vague or ambiguous (for example "
            '"I don\'t know" or "I\'m not sure"), otherwise 0.',
            {"Answer": response},
            '{"questions": [{"question": "...", "noncommittal": 0 or 1}, ...]}',
        )
        generated: list[tuple[str, int]] = yield Ask(prompt, _v_questions)
        generated = generated[: self.strictness]
        questions = [q for q, _ in generated]
        flags = [f for _, f in generated]
        vectors = yield Embed([question, *questions], optional=True)
        if vectors is None:
            res = self.result(None, reason="Embedding failed.", questions=questions)
            res.error = "EmbeddingError: embedder raised while embedding questions"
            return res
        sims = [cosine(vectors[0], v) for v in vectors[1:]]
        mean_sim = sum(sims) / len(sims)
        gated = all(flags) if self.noncommittal_gate == "all" else any(flags)
        score = max(0.0, mean_sim) * int(not gated)
        return self.result(
            score,
            reason=("Noncommittal answer." if gated else f"Mean cosine {mean_sim:.3f}."),
            generated_questions=questions,
            noncommittal=flags,
            similarities=sims,
        )

    def _statement_flow(self, question: str, response: str) -> Flow:
        statements = yield from extract_claims(response, None, "high")
        if not statements:
            return self.result(None, reason="Response has no statements.")
        numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(statements))
        prompt = LLMJudge.build_prompt(
            "For each numbered statement decide whether it is relevant to answering the "
            'input: "yes" (relevant), "no" (irrelevant), or "idk" (ambiguous / supporting '
            "information). Give a reason before each verdict.",
            {"Input": question, "Statements": numbered},
            '{"verdicts": [{"reason": "...", "verdict": "yes|no|idk"}]}',
        )
        verdicts: list[str] = yield Ask(prompt, v_verdicts(len(statements), coerce=to_ternary))
        ok = sum(v != "no" for v in verdicts)
        return self.result(
            ok / len(statements),
            reason=f"{ok}/{len(statements)} statements relevant.",
            statements=statements,
            verdicts=verdicts,
        )


# ═════════════════════════════════════════════════════════════════════════
class Groundedness(FlowMetric):
    """TruLens groundedness: each response sentence scored 0-3 for evidence in the
    contexts, normalised by /3 and averaged.  Trivial sentences (greetings,
    questions) are skipped when ``filter_trivial``.  No sentences -> ``None``.
    """

    name = "groundedness"
    required_fields = ()

    def __init__(
        self,
        llm: Any = None,
        *,
        filter_trivial: bool = True,
        threshold: float | None = 0.5,
        max_context_chars: int | None = 6000,
        max_retries: int = 2,
    ) -> None:
        super().__init__(
            llm, threshold=threshold, max_context_chars=max_context_chars, max_retries=max_retries
        )
        self.filter_trivial = filter_trivial

    def _flow(self, sample: GoldenSample) -> Flow:
        response: str = need(sample, "response")
        contexts = self.contexts(need(sample, "retrieved_contexts"))
        sentences = split_sentences(response)
        if self.filter_trivial:
            sentences = [s for s in sentences if not is_trivial(s)]
        if not sentences:
            return self.result(None, reason="No non-trivial sentences to ground.")
        if not contexts:
            return self.result(0.0, reason="No contexts.", sentences=sentences)
        numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
        prompt = LLMJudge.build_prompt(
            "You are checking whether each numbered statement is grounded in the source. "
            "For every statement quote the supporting evidence from the source (or say none) "
            "and give a score from 0 to 3: 0 = no supporting evidence, 1 = weak or partial "
            "evidence, 2 = mostly supported, 3 = fully supported by the source.",
            {"Source": join_contexts(contexts), "Statements": numbered},
            '{"scores": [{"statement": "...", "evidence": "...", "score": 0-3}]}',
        )
        scores: list[float] = yield Ask(prompt, v_scores(len(sentences), 0.0, 3.0))
        normed = [s / 3.0 for s in scores]
        return self.result(
            sum(normed) / len(normed),
            reason=f"Mean evidence score {sum(scores) / len(scores):.2f}/3.",
            sentences=sentences,
            raw_scores=scores,
        )


# ═════════════════════════════════════════════════════════════════════════
def _f_beta(p: float, r: float, beta: float) -> float:
    b2 = beta * beta
    denom = b2 * p + r
    return 0.0 if denom == 0 else (1 + b2) * p * r / denom


class FactualCorrectness(FlowMetric):
    """Ragas factual correctness: claim-level NLI in both directions.

    TP = response claims entailed by the reference, FP = response claims not
    entailed, FN = reference claims not entailed by the response.
    ``P = TP/(TP+FP)``, ``R = TP/(TP+FN)``, ``F_beta``.  ``mode`` = ``f1`` /
    ``precision`` / ``recall``.  Undefined parts -> ``None``.
    """

    name = "factual_correctness"
    required_fields = ()

    def __init__(
        self,
        llm: Any = None,
        *,
        mode: str = "f1",
        beta: float = 1.0,
        atomicity: str = "high",
        threshold: float | None = 0.5,
        max_retries: int = 2,
    ) -> None:
        super().__init__(llm, threshold=threshold, max_retries=max_retries)
        if mode not in ("f1", "precision", "recall"):
            raise ValueError("mode must be 'f1', 'precision' or 'recall'")
        self.mode = mode
        self.beta = beta
        self.atomicity = atomicity

    def _flow(self, sample: GoldenSample) -> Flow:
        response: str = need(sample, "response")
        reference: str = need(sample, "reference")
        resp_claims = yield from extract_claims(response, sample.user_input, self.atomicity)
        ref_claims: list[str] = []
        if self.mode != "precision":
            ref_claims = yield from extract_claims(reference, sample.user_input, self.atomicity)
        resp_in_ref = yield from entailment(reference, resp_claims)
        ref_in_resp: list[int] = []
        if self.mode != "precision":
            ref_in_resp = yield from entailment(response, ref_claims)
        tp = sum(resp_in_ref)
        fp = len(resp_claims) - tp
        fn = len(ref_in_resp) - sum(ref_in_resp)
        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        if self.mode == "precision":
            score = precision
        elif self.mode == "recall":
            score = recall if ref_claims else None
        elif not ref_claims:
            score = None
        else:
            score = _f_beta(precision or 0.0, recall or 0.0, self.beta)
        return self.result(
            score,
            reason=f"TP={tp} FP={fp} FN={fn}",
            tp=tp,
            fp=fp,
            fn=fn,
            precision=precision,
            recall=recall,
            response_claims=resp_claims,
            reference_claims=ref_claims,
        )


# ═════════════════════════════════════════════════════════════════════════
def _v_classification(data: Any) -> dict[str, list[str]]:
    if not isinstance(data, dict):
        raise ValueError("Expected an object with TP / FP / FN lists")
    norm = {str(k).strip().upper(): v for k, v in data.items()}
    out: dict[str, list[str]] = {}
    for key in ("TP", "FP", "FN"):
        value = norm.get(key, [])
        if not isinstance(value, list):
            raise ValueError(f"{key} must be a list")
        out[key] = [str(x.get("statement", x)) if isinstance(x, dict) else str(x) for x in value]
    return out


class AnswerCorrectness(FlowMetric):
    """Legacy Ragas answer correctness: ``w1 * F1_factual + w2 * semantic_similarity``.

    Statements of the answer and the ground truth are classified TP / FP / FN in
    one judge call; ``F1 = TP / (TP + 0.5 (FP + FN))``.  ``weights`` default
    ``(0.75, 0.25)`` and are normalised (``np.average`` semantics); without an
    embedder the similarity part is dropped.
    """

    name = "answer_correctness"
    required_fields = ()

    def __init__(
        self,
        llm: Any = None,
        *,
        embedder: Any = None,
        weights: Sequence[float] = (0.75, 0.25),
        threshold: float | None = 0.5,
        max_retries: int = 2,
    ) -> None:
        super().__init__(llm, embedder=embedder, threshold=threshold, max_retries=max_retries)
        if len(weights) != 2 or any(w < 0 for w in weights) or sum(weights) == 0:
            raise ValueError("weights must be two non-negative numbers, not both zero")
        self.weights = (float(weights[0]), float(weights[1]))

    def _flow(self, sample: GoldenSample) -> Flow:
        response: str = need(sample, "response")
        reference: str = need(sample, "reference")
        answer_st = yield from extract_claims(response, sample.user_input)
        truth_st = yield from extract_claims(reference, sample.user_input)
        f1: float | None
        classes: dict[str, list[str]] = {"TP": [], "FP": [], "FN": []}
        if not answer_st and not truth_st:
            f1 = None
        elif not answer_st or not truth_st:
            f1 = 0.0
            classes = {"TP": [], "FP": answer_st, "FN": truth_st}
        else:
            prompt = LLMJudge.build_prompt(
                "Given a ground truth and an answer, each broken into statements, classify "
                "every answer statement as TP (supported by the ground truth) or FP (not "
                "supported), and every ground-truth statement missing from the answer as FN. "
                "Each statement goes in exactly one list. Give a reason for each.",
                {
                    "Question": sample.user_input or "",
                    "Answer statements": answer_st,
                    "Ground-truth statements": truth_st,
                },
                '{"TP": [{"statement": "...", "reason": "..."}], "FP": [...], "FN": [...]}',
            )
            classes = yield Ask(prompt, _v_classification)
            tp, fp, fn = (len(classes[k]) for k in ("TP", "FP", "FN"))
            f1 = tp / (tp + 0.5 * (fp + fn)) if (tp + fp + fn) else None
        if f1 is None:
            return self.result(None, reason="No statements on either side.")
        sim: float | None = None
        w_f1, w_sim = self.weights
        if self.embedder is not None and w_sim > 0:
            vecs = yield Embed([response, reference], optional=True)
            if vecs is not None:
                sim = max(0.0, cosine(vecs[0], vecs[1]))
        if sim is None:
            w_sim = 0.0
        if w_f1 + w_sim == 0:
            return self.result(None, reason="Similarity unavailable and factual weight is 0.")
        score = (w_f1 * f1 + w_sim * (sim or 0.0)) / (w_f1 + w_sim)
        return self.result(
            score,
            reason=f"factual F1={f1:.3f}" + (f", similarity={sim:.3f}" if sim is not None else ""),
            factual_f1=f1,
            semantic_similarity=sim,
            classification=classes,
        )


# ═════════════════════════════════════════════════════════════════════════
class HallucinationRate(FlowMetric):
    """Hallucination rate (lower is better); ``definition=``:

    * ``"claim"`` (RAGChecker): response claims entailed by neither the contexts
      nor the reference (reference optional) / #claims.
    * ``"response"`` (HHEM leaderboard): 1.0 if strict faithfulness < ``consistency_threshold``
      else 0.0 — the dataset mean is the share of hallucinated responses.
    * ``"context"`` (DeepEval): #contexts contradicted by the response / #contexts
      (uses ``reference_contexts`` when present, else ``retrieved_contexts``).
    """

    name = "hallucination_rate"
    higher_is_better = False
    required_fields = ()

    def __init__(
        self,
        llm: Any = None,
        *,
        definition: str = "claim",
        consistency_threshold: float = 0.5,
        threshold: float | None = 0.5,
        max_context_chars: int | None = 6000,
        max_retries: int = 2,
    ) -> None:
        super().__init__(
            llm, threshold=threshold, max_context_chars=max_context_chars, max_retries=max_retries
        )
        if definition not in ("claim", "response", "context"):
            raise ValueError("definition must be 'claim', 'response' or 'context'")
        self.definition = definition
        self.consistency_threshold = consistency_threshold

    def _flow(self, sample: GoldenSample) -> Flow:
        response: str = need(sample, "response")
        if self.definition == "context":
            return (yield from self._context_flow(sample, response))
        contexts = self.contexts(need(sample, "retrieved_contexts"))
        claims = yield from extract_claims(response, sample.user_input)
        if not claims:
            return self.result(None, reason="Response has no claims.")
        in_ctx = yield from entailment(join_contexts(contexts) if contexts else "", claims)
        if self.definition == "response":
            faith = sum(in_ctx) / len(claims)
            hallucinated = faith < self.consistency_threshold
            return self.result(
                float(hallucinated),
                reason=f"Faithfulness {faith:.3f} vs threshold {self.consistency_threshold}.",
                faithfulness=faith,
                claims=claims,
            )
        in_ref = [0] * len(claims)
        if sample.reference:
            in_ref = yield from entailment(sample.reference, claims)
        bad = [c for c, a, b in zip(claims, in_ctx, in_ref, strict=True) if not a and not b]
        return self.result(
            len(bad) / len(claims),
            reason=f"{len(bad)}/{len(claims)} claims unsupported by contexts and reference.",
            hallucinated_claims=bad,
            claims=claims,
        )

    def _context_flow(self, sample: GoldenSample, response: str) -> Flow:
        source = sample.reference_contexts or need(sample, "retrieved_contexts")
        contexts = self.contexts(source)
        if not contexts:
            return self.result(None, reason="No contexts to contradict.")
        if not response.strip():
            return self.result(0.0, reason="Empty response contradicts nothing.")
        asks = [
            Ask(
                LLMJudge.build_prompt(
                    "Does the output contradict the context? Only an explicit contradiction "
                    "counts; missing information is not a contradiction.",
                    {"Context": c, "Output": response},
                    '{"reason": "...", "contradicted": 0 or 1}',
                ),
                v_single(("contradicted", "verdict")),
            )
            for c in contexts
        ]
        flags: list[int] = yield asks
        return self.result(
            sum(flags) / len(flags),
            reason=f"{sum(flags)}/{len(flags)} contexts contradicted.",
            contradicted=flags,
        )


# ═════════════════════════════════════════════════════════════════════════
class Completeness(FlowMetric):
    """MLflow-style completeness.

    ``mode="question"``: the judge splits ``user_input`` into sub-requests and
    rates each ``addressed`` in {1, 0.5, 0}; score = mean.  ``mode="reference"``:
    factual-correctness *recall* against ``reference``.  No sub-requests -> ``None``.
    """

    name = "completeness"
    required_fields = ()

    def __init__(
        self,
        llm: Any = None,
        *,
        mode: str = "question",
        threshold: float | None = 0.5,
        max_retries: int = 2,
    ) -> None:
        super().__init__(llm, threshold=threshold, max_retries=max_retries)
        if mode not in ("question", "reference"):
            raise ValueError("mode must be 'question' or 'reference'")
        self.mode = mode

    def _flow(self, sample: GoldenSample) -> Flow:
        response: str = need(sample, "response")
        if self.mode == "reference":
            inner = FactualCorrectness(self.judge, mode="recall", threshold=self.threshold)
            res = yield from inner._flow(sample)
            return self.result(res.score, reason=res.reason, **res.details)
        question: str = need(sample, "user_input")
        prompt = LLMJudge.build_prompt(
            "List every distinct sub-question or request contained in the user input. "
            "A simple question has exactly one.",
            {"User input": question},
            '{"sub_requests": ["...", ...]}',
        )
        subs: list[str] = yield Ask(prompt, v_strings)
        if not subs:
            return self.result(None, reason="No sub-requests found.")
        if not response.strip():
            return self.result(0.0, reason="Empty response.", sub_requests=subs)
        numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(subs))
        judge_prompt = LLMJudge.build_prompt(
            "For each numbered sub-request decide whether the response addresses it: "
            "1 = fully addressed, 0.5 = partially addressed, 0 = not addressed. "
            "Give a reason before each score.",
            {"Sub-requests": numbered, "Response": response},
            '{"scores": [{"reason": "...", "addressed": 1 | 0.5 | 0}]}',
        )
        scores: list[float] = yield Ask(
            judge_prompt,
            v_verdicts(len(subs), ("addressed", "score"), lambda x: clamp(to_number(x))),
        )
        return self.result(
            sum(scores) / len(scores),
            reason=f"{sum(scores):g}/{len(scores)} sub-requests addressed.",
            sub_requests=subs,
            addressed=scores,
        )


# ═════════════════════════════════════════════════════════════════════════
def parse_citations(text: str) -> list[str]:
    """``"... [1][doc-3, 4]"`` -> ``["1", "doc-3", "4"]`` (order kept, deduplicated)."""
    out: list[str] = []
    for m in _CITATION.finditer(text):
        for part in re.split(r"[,;]", m.group(1)):
            label = part.strip()
            if label and label not in out:
                out.append(label)
    return out


class CitationAccuracy(FlowMetric):
    """ALCE citation recall / precision.

    Citations ``[1]`` (1-based index into ``retrieved_contexts``) or ``[doc_id]``
    (matched against ``retrieved_context_ids``) are parsed per sentence.

    * recall — a non-trivial sentence scores 1 if it cites something and the
      concatenation of its cited passages entails it; mean over sentences.
    * precision — a citation is irrelevant if it alone does not entail the
      sentence *and* the remaining citations still do (when the full set does not
      entail the sentence, none of its citations count as relevant); phantom
      citations (unknown ids) are irrelevant.

    ``mode`` = ``f1`` (default) / ``precision`` / ``recall``.
    """

    name = "citation_accuracy"
    required_fields = ()

    def __init__(
        self,
        llm: Any = None,
        *,
        mode: str = "f1",
        index_base: int = 1,
        threshold: float | None = 0.5,
        max_context_chars: int | None = 6000,
        max_retries: int = 2,
    ) -> None:
        super().__init__(
            llm, threshold=threshold, max_context_chars=max_context_chars, max_retries=max_retries
        )
        if mode not in ("f1", "precision", "recall"):
            raise ValueError("mode must be 'f1', 'precision' or 'recall'")
        self.mode = mode
        self.index_base = index_base

    def _resolve(self, label: str, contexts: list[str], ids: list[str]) -> int | None:
        if label in ids:
            return ids.index(label)
        m = re.fullmatch(
            r"(?:doc|source|ref|passage|context)?\s*[-_ #]?\s*(\d+)", label, re.IGNORECASE
        )
        if m:
            idx = int(m.group(1)) - self.index_base
            if 0 <= idx < len(contexts):
                return idx
        return None

    def _cited(
        self, sentences: list[str], contexts: list[str], ids: list[str]
    ) -> tuple[list[list[int]], list[str], int]:
        """Passage indexes cited per sentence, unknown labels, and the number of citations."""
        cited: list[list[int]] = []
        phantom: list[str] = []
        n_citations = 0
        for s in sentences:
            labels = parse_citations(s)
            n_citations += len(labels)
            idxs: list[int] = []
            for lab in labels:
                idx = self._resolve(lab, contexts, ids)
                if idx is None:
                    phantom.append(lab)
                elif idx not in idxs:
                    idxs.append(idx)
            cited.append(idxs)
        return cited, phantom, n_citations

    def _combine(self, precision: float | None, recall: float) -> float | None:
        if self.mode == "recall":
            return recall
        if self.mode == "precision":
            return precision
        if not precision or not recall:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    @staticmethod
    def _entailed(
        contexts: list[str], claims: list[str], cited: list[list[int]]
    ) -> Generator[Step, Any, dict[int, int]]:
        """Is each citing sentence entailed by all its passages together?"""
        citing = [i for i, passages in enumerate(cited) if passages]
        replies: list[list[int]] = yield [
            nli_ask(join_contexts([contexts[p] for p in cited[i]]), [claims[i]]) for i in citing
        ]
        return {i: reply[0] for i, reply in zip(citing, replies, strict=True)}

    @staticmethod
    def _count_irrelevant(
        contexts: list[str], claims: list[str], cited: dict[int, list[int]]
    ) -> Generator[Step, Any, int]:
        """Leave-one-out: citations that support nothing alone and are not needed."""
        checks = [(i, p) for i, passages in cited.items() if len(passages) > 1 for p in passages]
        asks: list[Any] = []
        for i, p in checks:
            others = [contexts[x] for x in cited[i] if x != p]
            asks.append(nli_ask(join_contexts([contexts[p]]), [claims[i]]))
            asks.append(nli_ask(join_contexts(others), [claims[i]]))
        replies: list[list[int]] = yield asks
        pairs = zip(replies[::2], replies[1::2], strict=True)
        return sum(1 for alone, rest in pairs if not alone[0] and rest[0])

    def _flow(self, sample: GoldenSample) -> Flow:
        response: str = need(sample, "response")
        contexts = self.contexts(need(sample, "retrieved_contexts"))
        ids = list(sample.retrieved_context_ids or [])
        sentences = [s for s in split_sentences(response) if not is_trivial(s)]
        if not sentences:
            return self.result(None, reason="No statements that need citations.")
        cited, phantom, n_citations = self._cited(sentences, contexts, ids)
        claims = [_CITATION.sub("", s).strip() for s in sentences]
        entailed = yield from self._entailed(contexts, claims, cited)
        supported = {i: cited[i] for i, ok in entailed.items() if ok}
        irrelevant = yield from self._count_irrelevant(contexts, claims, supported)
        relevant = sum(len(passages) for passages in supported.values()) - irrelevant
        recall = sum(entailed.values()) / len(sentences)
        precision = relevant / n_citations if n_citations else None
        return self.result(
            self._combine(precision, recall),
            reason=f"citation recall={recall:.3f}, precision="
            + ("n/a" if precision is None else f"{precision:.3f}"),
            citation_recall=recall,
            citation_precision=precision,
            n_citations=n_citations,
            phantom_citations=phantom,
            invalid_citation_rate=(len(phantom) / n_citations) if n_citations else None,
            sentences=sentences,
        )


__all__ = [
    "AnswerCorrectness",
    "AnswerRelevancy",
    "CitationAccuracy",
    "Completeness",
    "FactualCorrectness",
    "Faithfulness",
    "Groundedness",
    "HallucinationRate",
    "entailment",
    "extract_claims",
    "extract_claims_many",
    "is_trivial",
    "parse_citations",
]
