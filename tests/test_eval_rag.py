"""Offline tests for ractogateway.evaluation.rag (fake judges + fake embedders)."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import pytest

from ractogateway.evaluation import GoldenSample, LLMJudge, aevaluate, evaluate
from ractogateway.evaluation._text import split_sentences, token_containment, tokens
from ractogateway.evaluation.rag import (
    AnswerCorrectness,
    AnswerRelevancy,
    CitationAccuracy,
    Completeness,
    ContainsReference,
    ContextEntityRecall,
    ContextPrecision,
    ContextPrecisionWithoutReference,
    ContextRecall,
    ContextRelevance,
    ConversationalFaithfulness,
    ConversationalRelevancy,
    ExactMatch,
    FactualCorrectness,
    Faithfulness,
    Groundedness,
    HallucinationRate,
    LexicalFaithfulness,
    NoiseSensitivity,
    NonLLMContextPrecision,
    NonLLMContextRecall,
    RAGCheckerEvaluator,
    SemanticSimilarity,
    StringPresence,
    TokenF1,
    average_precision,
    parse_citations,
    rag_metrics,
    tfidf_cosine,
)

# ═════════════════════════════════════════════════════════════════════════
# fake judge: a deterministic "oracle" that reads the prompt sections
# ═════════════════════════════════════════════════════════════════════════


def section(prompt: str, name: str) -> str:
    m = re.search(rf"### {re.escape(name)}\n(.*?)\n(?=### )", prompt, re.S)
    return m.group(1).strip() if m else ""


def numbered(text: str) -> list[str]:
    return [re.sub(r"^\d+\.\s*", "", ln).strip() for ln in text.splitlines() if ln.strip()]


def supported(statement: str, context: str) -> bool:
    return token_containment(statement, context) >= 0.99


class Oracle:
    """Answers every judge prompt used by the RAG metrics from the prompt itself."""

    def __init__(self, overrides: dict[str, Any] | None = None) -> None:
        self.prompts: list[str] = []
        self.overrides = overrides or {}

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        for marker, reply in self.overrides.items():
            if marker in prompt:
                return reply(prompt) if callable(reply) else reply
        return json.dumps(self.answer(prompt))

    def answer(self, p: str) -> Any:  # noqa: PLR0911
        if "atomic, standalone factual statements" in p:
            return {"statements": split_sentences(section(p, "Text"))}
        if "natural-language inference" in p:
            ctx, sts = section(p, "Context"), numbered(section(p, "Statements"))
            if "yes|no|idk" in p:
                return {
                    "verdicts": [
                        {
                            "reason": "r",
                            "verdict": "yes"
                            if supported(s, ctx)
                            else ("no" if "not" in tokens(s) else "idk"),
                        }
                        for s in sts
                    ]
                }
            return {"verdicts": [{"reason": "r", "verdict": int(supported(s, ctx))} for s in sts]}
        if "context was useful" in p:
            return {"reason": "r", "verdict": int("REL" in section(p, "Context"))}
        if "attributed to the context" in p:
            ctx, sts = section(p, "Context"), numbered(section(p, "Statements"))
            return {"classifications": [{"attributed": int(supported(s, ctx))} for s in sts]}
        if "Extract every named entity" in p:
            return {"entities": re.findall(r"\b[A-Z][a-z]+\b|\b\d{4}\b", section(p, "Text"))}
        if "grounded in the source" in p:
            src, sts = section(p, "Source"), numbered(section(p, "Statements"))
            return {"scores": [{"score": 3 if supported(s, src) else 0} for s in sts]}
        if "Generate 3 different questions" in p:
            return {
                "questions": [
                    {"question": "q1", "noncommittal": 0},
                    {"question": "q2", "noncommittal": 0},
                    {"question": "q3", "noncommittal": 0},
                ]
            }
        raise AssertionError(f"unexpected prompt: {p[:120]}")


SAMPLE = GoldenSample(
    id="s1",
    user_input="Tell me about Paris.",
    response="Paris is the capital of France. The Eiffel tower is in Berlin.",
    reference="Paris is the capital of France. Paris hosts the Louvre.",
    retrieved_contexts=["Paris is the capital of France.", "Lyon is famous for food."],
)


# ═════════════════════════════════════════════════════════════════════════
# formulas
# ═════════════════════════════════════════════════════════════════════════


def test_average_precision_hand_computed() -> None:
    assert average_precision([1, 0, 1]) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision([0, 1]) == pytest.approx(0.5)
    assert average_precision([1, 1]) == pytest.approx(1.0)
    assert average_precision([0, 0, 0]) == 0.0
    assert average_precision([]) == 0.0


def test_parse_citations() -> None:
    assert parse_citations("A [1][doc-3, 4]. B [1].") == ["1", "doc-3", "4"]
    assert parse_citations("no cites") == []


# ═════════════════════════════════════════════════════════════════════════
# faithfulness family
# ═════════════════════════════════════════════════════════════════════════


def test_faithfulness_basic_and_async_parity() -> None:
    m = Faithfulness(llm=Oracle())
    res = m.score(SAMPLE)
    assert res.score == pytest.approx(0.5)
    assert res.details["unsupported_claims"] == ["The Eiffel tower is in Berlin."]
    assert res.passed is True  # 0.5 >= 0.5


async def test_faithfulness_async() -> None:
    res = await Faithfulness(llm=Oracle()).ascore(SAMPLE)
    assert res.score == pytest.approx(0.5)


async def test_async_judge_callable() -> None:
    oracle = Oracle()

    async def judge(prompt: str) -> str:
        return oracle(prompt)

    res = await Faithfulness(llm=judge).ascore(SAMPLE)
    assert res.score == pytest.approx(0.5)


def test_faithfulness_edge_cases() -> None:
    m = Faithfulness(llm=Oracle())
    empty = SAMPLE.model_copy(update={"response": ""})
    assert m.score(empty).score is None  # zero claims -> undefined, never 0
    no_ctx = SAMPLE.model_copy(update={"retrieved_contexts": []})
    assert m.score(no_ctx).score == 0.0
    oracle = Oracle()
    Faithfulness(llm=oracle).score(no_ctx)
    assert not any("natural-language inference" in p for p in oracle.prompts)


def test_faithfulness_lenient_mode() -> None:
    s = SAMPLE.model_copy(
        update={"response": "Paris is the capital of France. Paris is not in Spain. Rome is old."}
    )
    # strict: 1/3; lenient: idk ("Rome is old") passes, "not" claim -> no
    assert Faithfulness(llm=Oracle()).score(s).score == pytest.approx(1 / 3)
    assert Faithfulness(llm=Oracle(), mode="lenient").score(s).score == pytest.approx(2 / 3)
    strict_idk = Faithfulness(llm=Oracle(), mode="lenient", penalize_ambiguous=True)
    assert strict_idk.score(s).score == pytest.approx(1 / 3)


def test_malformed_json_retries_then_succeeds() -> None:
    calls = {"n": 0}
    oracle = Oracle()

    def flaky(prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "sorry, I cannot produce JSON"
        return oracle(prompt)

    assert Faithfulness(llm=flaky).score(SAMPLE).score == pytest.approx(0.5)


def test_malformed_json_surfaces_error_via_runner() -> None:
    report = evaluate([SAMPLE.model_dump()], [Faithfulness(llm=lambda p: "not json")])
    res = report.samples[0].results["faithfulness"]
    assert res.score is None
    assert res.error is not None and "JudgeError" in res.error
    assert report.summary()["faithfulness"].errors == 1


def test_wrong_verdict_count_is_rejected() -> None:
    def short(prompt: str) -> str:
        if "natural-language inference" in prompt:
            return json.dumps({"verdicts": [{"verdict": 1}]})  # 1 instead of 2
        return Oracle()(prompt)

    report = evaluate([SAMPLE.model_dump()], [Faithfulness(llm=short)])
    assert report.samples[0].results["faithfulness"].error is not None


def test_missing_field_is_dataset_error() -> None:
    s = GoldenSample(id="x", response="Paris is big.")
    report = evaluate([s.model_dump()], [Faithfulness(llm=Oracle())])
    assert "DatasetError" in (report.samples[0].results["faithfulness"].error or "")


def test_long_context_is_truncated() -> None:
    oracle = Oracle()
    long_ctx = "Paris is the capital of France. " + "filler " * 5000
    s = SAMPLE.model_copy(update={"retrieved_contexts": [long_ctx]})
    Faithfulness(llm=oracle, max_context_chars=200).score(s)
    nli = next(p for p in oracle.prompts if "natural-language inference" in p)
    assert "[truncated]" in nli
    assert len(nli) < 2000


def test_groundedness_clamps_and_filters_trivial() -> None:
    s = SAMPLE.model_copy(
        update={"response": "Hello! Paris is the capital of France. Is it nice? Berlin is cold."}
    )
    res = Groundedness(llm=Oracle()).score(s)
    assert res.details["sentences"] == ["Paris is the capital of France.", "Berlin is cold."]
    assert res.score == pytest.approx(0.5)
    out_of_range = Oracle({"grounded in the source": json.dumps({"scores": [{"score": 7}]})})
    one = SAMPLE.model_copy(update={"response": "Paris is the capital of France."})
    assert Groundedness(llm=out_of_range).score(one).score == 1.0
    negative = Oracle({"grounded in the source": json.dumps({"scores": [{"score": -4}]})})
    assert Groundedness(llm=negative).score(one).score == 0.0
    assert Groundedness(llm=Oracle()).score(s.model_copy(update={"response": "Hi!"})).score is None


def test_hallucination_rate_definitions() -> None:
    s = SAMPLE.model_copy(update={"reference": None})
    res = HallucinationRate(llm=Oracle()).score(s)
    assert res.score == pytest.approx(0.5)
    assert res.passed is True  # lower is better: 0.5 <= 0.5
    # reference supplies support for a claim the contexts lack
    s2 = SAMPLE.model_copy(update={"reference": "The Eiffel tower is in Berlin."})
    assert HallucinationRate(llm=Oracle()).score(s2).score == 0.0
    resp = HallucinationRate(llm=Oracle(), definition="response", consistency_threshold=0.6)
    assert resp.score(s).score == 1.0
    ctx_judge = Oracle(
        {
            "contradict the context": lambda p: json.dumps(
                {"reason": "r", "contradicted": int("Lyon" in section(p, "Context"))}
            )
        }
    )
    ctx = HallucinationRate(llm=ctx_judge, definition="context").score(s)
    assert ctx.score == pytest.approx(0.5)


# ═════════════════════════════════════════════════════════════════════════
# relevancy
# ═════════════════════════════════════════════════════════════════════════

VECS = {
    "Tell me about Paris.": [1.0, 0.0],
    "q1": [1.0, 0.0],
    "q2": [0.0, 1.0],
    "q3": [1.0, 1.0],
}


def fake_embed(texts: list[str]) -> list[list[float]]:
    return [VECS.get(t, [0.5, 0.5]) for t in texts]


def test_answer_relevancy_formula() -> None:
    m = AnswerRelevancy(llm=Oracle(), embedder=fake_embed)
    res = m.score(SAMPLE)
    expected = (1.0 + 0.0 + 1 / math.sqrt(2)) / 3
    assert res.score == pytest.approx(expected)
    assert res.details["generated_questions"] == ["q1", "q2", "q3"]


def _questions(flags: list[int]) -> str:
    return json.dumps(
        {"questions": [{"question": f"q{i + 1}", "noncommittal": f} for i, f in enumerate(flags)]}
    )


def test_answer_relevancy_noncommittal_gates() -> None:
    marker = "Generate 3 different questions"
    some = Oracle({marker: _questions([1, 0, 0])})
    allnc = Oracle({marker: _questions([1, 1, 1])})
    assert AnswerRelevancy(llm=some, embedder=fake_embed).score(SAMPLE).score > 0
    any_gate = AnswerRelevancy(llm=some, embedder=fake_embed, noncommittal_gate="any")
    assert any_gate.score(SAMPLE).score == 0.0
    assert AnswerRelevancy(llm=allnc, embedder=fake_embed).score(SAMPLE).score == 0.0


def test_answer_relevancy_edge_cases() -> None:
    m = AnswerRelevancy(llm=Oracle(), embedder=fake_embed)
    assert m.score(SAMPLE.model_copy(update={"response": "  "})).score == 0.0

    def broken(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding service down")

    res = AnswerRelevancy(llm=Oracle(), embedder=broken).score(SAMPLE)
    assert res.score is None and res.error is not None


def test_answer_relevancy_statement_mode_without_embedder() -> None:
    judge = Oracle(
        {
            "relevant to answering the input": lambda p: json.dumps(
                {
                    "verdicts": [
                        {"verdict": "no" if "Berlin" in s else "yes"}
                        for s in numbered(section(p, "Statements"))
                    ]
                }
            )
        }
    )
    m = AnswerRelevancy(llm=judge)
    assert m.mode == "statement"
    assert m.score(SAMPLE).score == pytest.approx(0.5)


async def test_answer_relevancy_async_embedder_object() -> None:
    class Emb:
        def embed(self, texts: list[str]) -> list[list[float]]:
            raise AssertionError("sync path must not be used from ascore")

        async def aembed(self, texts: list[str]) -> list[list[float]]:
            return fake_embed(texts)

    res = await AnswerRelevancy(llm=Oracle(), embedder=Emb()).ascore(SAMPLE)
    assert res.score == pytest.approx((1.0 + 0.0 + 1 / math.sqrt(2)) / 3)


# ═════════════════════════════════════════════════════════════════════════
# context metrics
# ═════════════════════════════════════════════════════════════════════════

CP_SAMPLE = GoldenSample(
    user_input="q",
    reference="answer",
    response="resp",
    retrieved_contexts=["REL one", "noise", "REL two"],
)


def test_context_precision_pattern_101() -> None:
    res = ContextPrecision(llm=Oracle()).score(CP_SAMPLE)
    assert res.score == pytest.approx(0.8333333, abs=1e-6)
    assert res.details["verdicts"] == [1, 0, 1]
    assert res.details["judged_against"] == "reference"


async def test_context_precision_async_and_reference_free() -> None:
    res = await ContextPrecision(llm=Oracle()).ascore(CP_SAMPLE)
    assert res.score == pytest.approx(0.8333333, abs=1e-6)
    oracle = Oracle()
    no_ref = ContextPrecisionWithoutReference(llm=oracle)
    r2 = no_ref.score(CP_SAMPLE)
    assert r2.details["judged_against"] == "response"
    assert "### Answer\nresp" in oracle.prompts[0]
    assert (
        ContextPrecision(llm=Oracle())
        .score(CP_SAMPLE.model_copy(update={"retrieved_contexts": []}))
        .score
        is None
    )
    nothing = CP_SAMPLE.model_copy(update={"retrieved_contexts": ["a", "b"]})
    assert ContextPrecision(llm=Oracle()).score(nothing).score == 0.0


def test_context_recall() -> None:
    res = ContextRecall(llm=Oracle()).score(SAMPLE)
    assert res.score == pytest.approx(0.5)
    assert (
        ContextRecall(llm=Oracle())
        .score(SAMPLE.model_copy(update={"retrieved_contexts": []}))
        .score
        == 0.0
    )
    assert (
        ContextRecall(llm=Oracle()).score(SAMPLE.model_copy(update={"reference": ""})).score
        is None
    )
    claims = ContextRecall(llm=Oracle(), decompose="claims").score(SAMPLE)
    assert claims.score == pytest.approx(0.5)


def test_context_entity_recall() -> None:
    s = GoldenSample(
        reference="Marie Curie won in 1911 in Stockholm.",
        retrieved_contexts=["In 1911 Curie travelled.", "Marie was a scientist."],
    )
    res = ContextEntityRecall(llm=Oracle()).score(s)
    # reference entities: marie, curie, 1911, stockholm -> 3 found
    assert res.score == pytest.approx(3 / 4)
    no_ents = s.model_copy(update={"reference": "it was good."})
    assert ContextEntityRecall(llm=Oracle()).score(no_ents).score is None


def test_context_relevance_modes() -> None:
    def nvidia(prompt: str) -> str:
        if "Rate how relevant the context is to answering" in prompt:
            return json.dumps({"reason": "r", "rating": 2})
        return "garbage"  # second template always unparseable -> ignored

    res = ContextRelevance(llm=nvidia).score(SAMPLE)
    assert res.score == 1.0
    assert res.details["ratings"] == [2.0, None]

    report = evaluate([SAMPLE.model_dump()], [ContextRelevance(llm=lambda p: "x")])
    assert report.samples[0].results["context_relevance"].error is not None

    def chunk(prompt: str) -> str:
        return json.dumps(
            {"reason": "r", "score": 3 if "Paris" in section(prompt, "Context") else 0}
        )

    assert ContextRelevance(llm=chunk, mode="chunk").score(SAMPLE).score == pytest.approx(0.5)
    assert ContextRelevance(llm=chunk, mode="chunk", aggregate="max").score(SAMPLE).score == 1.0

    def stmt(prompt: str) -> str:
        rel = int("Paris" in section(prompt, "Context"))
        return json.dumps({"statements": [{"statement": "s", "verdict": rel}]})

    assert ContextRelevance(llm=stmt, mode="statement").score(SAMPLE).score == pytest.approx(0.5)
    empty = SAMPLE.model_copy(update={"retrieved_contexts": []})
    assert ContextRelevance(llm=chunk, mode="chunk").score(empty).score == 0.0


# claims A (correct, relevant ctx), B (wrong, relevant ctx), C (wrong, irrelevant ctx)
A = "Paris is in France."
B = "Paris has ten million cats."
C = "Berlin hosts the moon festival."
D = "France uses the euro."
NS_SAMPLE = GoldenSample(
    id="ns",
    user_input="Tell me facts.",
    response=f"{A} {B} {C}",
    reference=f"{A} {D}",
    retrieved_contexts=[f"{A} {B}", C],
)


def test_noise_sensitivity_relevant_and_irrelevant() -> None:
    rel = NoiseSensitivity(llm=Oracle(), mode="relevant")
    irr = NoiseSensitivity(llm=Oracle(), mode="irrelevant")
    assert rel.name == "noise_sensitivity_relevant"
    r1, r2 = rel.score(NS_SAMPLE), irr.score(NS_SAMPLE)
    assert r1.score == pytest.approx(1 / 3)
    assert r2.score == pytest.approx(1 / 3)
    assert r1.details["relevant_contexts"] == [True, False]
    assert rel.higher_is_better is False
    assert r1.passed is True


def test_noise_sensitivity_exclusive_flag() -> None:
    # C appears in both a relevant and an irrelevant context
    s = NS_SAMPLE.model_copy(update={"retrieved_contexts": [f"{A} {C}", C]})
    excl = NoiseSensitivity(llm=Oracle(), mode="irrelevant").score(s)
    incl = NoiseSensitivity(llm=Oracle(), mode="irrelevant", exclusive=False).score(s)
    assert excl.score == 0.0
    assert incl.score == pytest.approx(1 / 3)


# ═════════════════════════════════════════════════════════════════════════
# RAGChecker
# ═════════════════════════════════════════════════════════════════════════


def test_ragchecker_matrix_metrics() -> None:
    oracle = Oracle()
    rc = RAGCheckerEvaluator(oracle)
    out = rc.score_sample(NS_SAMPLE)
    s = {k.removeprefix("ragchecker_"): v.score for k, v in out.items()}
    assert s["precision"] == pytest.approx(1 / 3)
    assert s["recall"] == pytest.approx(1 / 2)
    assert s["f1"] == pytest.approx(0.4)
    assert s["claim_recall"] == pytest.approx(0.5)
    assert s["context_precision"] == pytest.approx(0.5)
    assert s["context_utilization"] == pytest.approx(1.0)
    assert s["noise_sensitivity_relevant"] == pytest.approx(1 / 3)
    assert s["noise_sensitivity_irrelevant"] == pytest.approx(1 / 3)
    assert s["hallucination"] == 0.0
    assert s["self_knowledge"] == 0.0
    assert s["faithfulness"] == 1.0
    assert len(oracle.prompts) == 6  # 2 extractions + gt + m + 2 chunks
    rc.score_sample(NS_SAMPLE)
    assert len(oracle.prompts) == 6  # cached


def test_ragchecker_plugs_into_evaluate_with_one_matrix() -> None:
    oracle = Oracle()
    rc = RAGCheckerEvaluator(oracle)
    report = evaluate([NS_SAMPLE.model_dump()], rc.metrics())
    assert len(report.metric_names()) == 11
    assert len(oracle.prompts) == 6
    hall = report.samples[0].results["ragchecker_hallucination"]
    assert hall.score == 0.0 and hall.passed is True  # lower is better


async def test_ragchecker_async_shares_one_matrix() -> None:
    oracle = Oracle()
    rc = RAGCheckerEvaluator(oracle)
    report = await aevaluate([NS_SAMPLE.model_dump()], rc.metrics())
    assert len(oracle.prompts) == 6
    assert report.samples[0].results["ragchecker_f1"].score == pytest.approx(0.4)


def test_ragchecker_undefined_and_selection() -> None:
    rc = RAGCheckerEvaluator(Oracle())
    s = NS_SAMPLE.model_copy(update={"response": "", "retrieved_contexts": []})
    out = rc.score_sample(s)
    assert out["ragchecker_precision"].score is None
    assert out["ragchecker_recall"].score == 0.0
    assert out["ragchecker_context_precision"].score is None
    assert [m.name for m in rc.metrics(["f1"])] == ["ragchecker_f1"]
    with pytest.raises(ValueError):
        rc.metrics(["bogus"])


# ═════════════════════════════════════════════════════════════════════════
# correctness / citations / completeness
# ═════════════════════════════════════════════════════════════════════════

FC = GoldenSample(response=f"{A} {B}", reference=f"{A} {D}")


def test_factual_correctness_modes() -> None:
    res = FactualCorrectness(llm=Oracle()).score(FC)
    assert (res.details["tp"], res.details["fp"], res.details["fn"]) == (1, 1, 1)
    assert res.score == pytest.approx(0.5)
    assert FactualCorrectness(llm=Oracle(), mode="precision").score(FC).score == 0.5
    assert FactualCorrectness(llm=Oracle(), mode="recall").score(FC).score == 0.5
    perfect = FC.model_copy(update={"response": f"{A} {D}"})
    assert FactualCorrectness(llm=Oracle()).score(perfect).score == pytest.approx(1.0)
    empty = FC.model_copy(update={"response": ""})
    assert FactualCorrectness(llm=Oracle()).score(empty).score == 0.0
    assert FactualCorrectness(llm=Oracle(), mode="precision").score(empty).score is None


def _classify(prompt: str) -> str:
    ans = json.loads(section(prompt, "Answer statements"))
    gt = json.loads(section(prompt, "Ground-truth statements"))
    gt_text, ans_text = " ".join(gt), " ".join(ans)
    return json.dumps(
        {
            "TP": [a for a in ans if supported(a, gt_text)],
            "FP": [a for a in ans if not supported(a, gt_text)],
            "FN": [g for g in gt if not supported(g, ans_text)],
        }
    )


def test_answer_correctness_weights() -> None:
    judge = Oracle({"classify every answer statement": _classify})
    f1_only = AnswerCorrectness(llm=judge).score(FC)  # no embedder -> factual only
    assert f1_only.score == pytest.approx(1 / (1 + 0.5 * 2))
    assert f1_only.details["semantic_similarity"] is None

    def emb(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]  # similarity 1

    both = AnswerCorrectness(llm=judge, embedder=emb).score(FC)
    assert both.score == pytest.approx(0.75 * 0.5 + 0.25 * 1.0)
    custom = AnswerCorrectness(llm=judge, embedder=emb, weights=(1, 1)).score(FC)
    assert custom.score == pytest.approx(0.75)
    with pytest.raises(ValueError):
        AnswerCorrectness(llm=judge, weights=(0, 0))


def test_citation_accuracy_alce() -> None:
    s = GoldenSample(
        response=(
            "Paris is the capital of France [1]. The tower is tall [1][2]. Berlin is big [9]."
        ),
        retrieved_contexts=["Paris is the capital of France.", "The tower is tall."],
    )
    res = CitationAccuracy(llm=Oracle()).score(s)
    assert res.details["citation_recall"] == pytest.approx(2 / 3)
    assert res.details["citation_precision"] == pytest.approx(0.5)
    assert res.details["phantom_citations"] == ["9"]
    p, r = 0.5, 2 / 3
    assert res.score == pytest.approx(2 * p * r / (p + r))
    assert CitationAccuracy(llm=Oracle(), mode="recall").score(s).score == pytest.approx(2 / 3)


def test_citation_accuracy_by_doc_id() -> None:
    s = GoldenSample(
        response="Paris is the capital of France [paris-doc].",
        retrieved_contexts=["Paris is the capital of France."],
        retrieved_context_ids=["paris-doc"],
    )
    assert CitationAccuracy(llm=Oracle()).score(s).score == 1.0
    uncited = s.model_copy(update={"response": "Paris is the capital of France."})
    res = CitationAccuracy(llm=Oracle()).score(uncited)
    assert res.details["citation_precision"] is None
    assert res.details["citation_recall"] == 0.0


def test_completeness() -> None:
    judge = Oracle(
        {
            "distinct sub-question": json.dumps({"sub_requests": ["capital?", "population?"]}),
            "addresses it": json.dumps({"scores": [{"addressed": 1}, {"addressed": 0.5}]}),
        }
    )
    s = SAMPLE.model_copy(update={"user_input": "Capital and population of France?"})
    assert Completeness(llm=judge).score(s).score == pytest.approx(0.75)
    none = Oracle({"distinct sub-question": json.dumps({"sub_requests": []})})
    assert Completeness(llm=none).score(s).score is None
    ref = Completeness(llm=Oracle(), mode="reference").score(FC)
    assert ref.score == pytest.approx(0.5)
    assert ref.name == "completeness"


# ═════════════════════════════════════════════════════════════════════════
# non-LLM
# ═════════════════════════════════════════════════════════════════════════


def test_exact_match_and_token_f1() -> None:
    s = GoldenSample(response="The Eiffel Tower!", reference="eiffel tower")
    assert ExactMatch().score(s).score == 1.0
    s2 = GoldenSample(response="Paris France", reference="Paris")
    assert TokenF1().score(s2).score == pytest.approx(2 * 0.5 * 1 / 1.5)
    assert ExactMatch().uses_llm is False


def test_semantic_similarity_backends() -> None:
    s = GoldenSample(response="the cat sat", reference="the cat sat")
    assert SemanticSimilarity().score(s).score == pytest.approx(1.0)
    assert SemanticSimilarity().score(s).details["backend"] == "tfidf"
    assert tfidf_cosine("alpha beta", "gamma delta") == 0.0

    def emb(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0], [-1.0, 0.0]]

    neg = GoldenSample(response="a", reference="b")
    assert SemanticSimilarity(emb).score(neg).score == 0.0
    assert SemanticSimilarity(emb, rescale=True).score(neg).score == pytest.approx(0.0)
    assert SemanticSimilarity().score(GoldenSample(response="", reference="x")).score == 0.0


def test_lexical_faithfulness() -> None:
    res = LexicalFaithfulness().score(SAMPLE)
    assert res.score == pytest.approx(0.5)
    assert LexicalFaithfulness(mode="soft").score(SAMPLE).score > 0.5
    assert LexicalFaithfulness().score(SAMPLE.model_copy(update={"response": ""})).score is None
    no_ctx = SAMPLE.model_copy(update={"retrieved_contexts": []})
    assert LexicalFaithfulness().score(no_ctx).score == 0.0


def test_non_llm_context_recall_precision() -> None:
    s = GoldenSample(
        retrieved_contexts=["Paris is the capital of France.", "noise text", "Lyon food guide"],
        reference_contexts=["capital of France", "Lyon food"],
    )
    assert NonLLMContextRecall().score(s).score == 1.0
    res = NonLLMContextPrecision().score(s)
    assert res.details["verdicts"] == [1, 0, 1]
    assert res.score == pytest.approx(0.8333333, abs=1e-6)
    assert NonLLMContextPrecision(ranked=False).score(s).score == pytest.approx(2 / 3)
    none = s.model_copy(update={"reference_contexts": []})
    assert NonLLMContextRecall().score(none).score is None
    nothing = s.model_copy(update={"retrieved_contexts": []})
    assert NonLLMContextPrecision().score(nothing).score is None
    assert NonLLMContextRecall().score(nothing).score == 0.0
    exact = NonLLMContextRecall(mode="exact").score(s)
    assert exact.score == 0.0


def test_string_presence_and_contains_reference() -> None:
    s = GoldenSample(response="The answer is 42, clearly.", reference="42")
    assert StringPresence().score(s).score == 1.0
    assert StringPresence(["answer", "nope"]).score(s).score == 0.0
    assert StringPresence(["answer", "nope"], require="any").score(s).score == 1.0
    assert ContainsReference().score(s).score == 1.0
    cat = GoldenSample(response="a category error", reference="cat")
    assert ContainsReference().score(cat).score == 0.0
    multi = GoldenSample(response="It is NYC.", reference="New York || NYC")
    assert ContainsReference().score(multi).score == 1.0


def test_unicode_multilingual() -> None:
    cjk = GoldenSample(response="日本の首都は東京です。", reference="東京")
    assert ContainsReference().score(cjk).score == 1.0
    accents = GoldenSample(response="Café crème", reference="café crème")
    assert ExactMatch().score(accents).score == 1.0
    hindi = GoldenSample(
        user_input="भारत की राजधानी?",
        response="नई दिल्ली भारत की राजधानी है।",
        retrieved_contexts=["नई दिल्ली भारत की राजधानी है।"],
    )
    assert Faithfulness(llm=Oracle()).score(hindi).score == 1.0
    assert LexicalFaithfulness().score(hindi).score == 1.0


# ═════════════════════════════════════════════════════════════════════════
# multi-turn
# ═════════════════════════════════════════════════════════════════════════

CONV = GoldenSample(
    id="c",
    conversation=[
        {"role": "user", "content": "Capital of France?"},
        {
            "role": "assistant",
            "content": "Paris is the capital of France.",
            "retrieved_contexts": ["Paris is the capital of France."],
        },
        {"role": "user", "content": "And Germany?"},
        {
            "role": "assistant",
            "content": "Munich is the capital of Germany.",
            "retrieval_context": ["Berlin is the capital of Germany."],
        },
        {"role": "assistant", "content": "Bye!"},
    ],
)


def test_conversational_faithfulness() -> None:
    res = ConversationalFaithfulness(llm=Oracle()).score(CONV)
    assert res.score == pytest.approx(0.5)  # turn1 = 1, turn3 = 0; "Bye!" has no contexts
    assert [t["turn"] for t in res.details["turns"]] == [1, 3]


async def test_conversational_relevancy_async() -> None:
    def judge(prompt: str) -> str:
        msg = section(prompt, "Assistant message")
        return json.dumps({"reason": "r", "verdict": int("capital" in msg)})

    res = await ConversationalRelevancy(llm=judge, window_size=2).ascore(CONV)
    assert res.score == pytest.approx(2 / 3)
    none = GoldenSample(conversation=[{"role": "user", "content": "hi"}])
    assert ConversationalRelevancy(llm=judge).score(none).score is None


# ═════════════════════════════════════════════════════════════════════════
# presets / end-to-end / parity
# ═════════════════════════════════════════════════════════════════════════


def test_rag_metrics_presets() -> None:
    non_llm = rag_metrics(preset="non_llm")
    assert all(not m.uses_llm for m in non_llm)
    with pytest.raises(ValueError):
        rag_metrics(preset="core")
    with pytest.raises(ValueError):
        rag_metrics(Oracle(), preset="weird")
    core = rag_metrics(Oracle(), fake_embed)
    assert [m.name for m in core] == [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "factual_correctness",
    ]
    full = rag_metrics(Oracle(), fake_embed, preset="full")
    names = [m.name for m in full]
    assert len(names) == len(set(names))


def test_end_to_end_non_llm_report() -> None:
    data = [
        {
            "question": "Capital of France?",
            "answer": "Paris is the capital of France.",
            "ground_truth": "Paris",
            "contexts": ["Paris is the capital of France."],
            "reference_contexts": ["capital of France"],
        },
        {
            "question": "Capital of Spain?",
            "answer": "",
            "ground_truth": "Madrid",
            "contexts": [],
            "reference_contexts": ["Madrid is the capital"],
        },
    ]
    report = evaluate(data, rag_metrics(preset="non_llm"))
    summary = report.summary()
    assert summary["contains_reference"].mean == pytest.approx(0.5)
    assert summary["non_llm_context_recall"].mean == pytest.approx(0.5)
    assert "| exact_match |" in report.to_markdown()


async def test_sync_async_parity_many_metrics() -> None:
    metrics = [
        Faithfulness(llm=Oracle()),
        ContextPrecision(llm=Oracle()),
        ContextRecall(llm=Oracle()),
        NoiseSensitivity(llm=Oracle()),
        FactualCorrectness(llm=Oracle()),
        Groundedness(llm=Oracle()),
        CitationAccuracy(llm=Oracle()),
        LexicalFaithfulness(),
        SemanticSimilarity(),
    ]
    for m in metrics:
        sync, asyn = m.score(NS_SAMPLE), await m.ascore(NS_SAMPLE)
        assert sync.score == asyn.score, m.name


def test_existing_llm_judge_is_reused() -> None:
    judge = LLMJudge(Oracle(), max_retries=0)
    m = Faithfulness(llm=judge)
    assert m.judge is judge
    m.score(SAMPLE)
    assert judge.calls == 2


def test_llm_metric_requires_llm() -> None:
    from ractogateway.evaluation import JudgeError

    with pytest.raises(JudgeError):
        Faithfulness()
