"""Language / script detection, multilingual answer consistency and translation quality."""

from __future__ import annotations

import unicodedata
from collections import Counter
from typing import Any

from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._errors import DatasetError
from ractogateway.evaluation._judge import LLMJudge
from ractogateway.evaluation.llm._common import (
    JudgeCall,
    JudgedMetric,
    JudgePlan,
    as_float,
    require_keys,
)
from ractogateway.evaluation.llm._overlap import chrf

_SCRIPT_PREFIXES = (
    "LATIN", "CYRILLIC", "GREEK", "ARABIC", "HEBREW", "DEVANAGARI", "BENGALI", "TAMIL",
    "TELUGU", "GUJARATI", "GURMUKHI", "KANNADA", "MALAYALAM", "THAI", "HANGUL", "HIRAGANA",
    "KATAKANA", "ARMENIAN", "GEORGIAN", "ETHIOPIC", "SINHALA", "KHMER", "LAO", "MYANMAR",
)  # fmt: skip


def char_script(ch: str) -> str | None:
    """Unicode script of a letter (``"Han"`` for CJK ideographs), ``None`` otherwise."""
    if not ch.isalpha():
        return None
    name = unicodedata.name(ch, "")
    if name.startswith("CJK") or "IDEOGRAPH" in name:
        return "Han"
    for prefix in _SCRIPT_PREFIXES:
        if name.startswith(prefix):
            return prefix.capitalize()
    return None


def script_counts(text: str) -> Counter[str]:
    return Counter(s for ch in text if (s := char_script(ch)) is not None)


def detect_script(text: str) -> str | None:
    """Dominant script of *text* (``"Latin"``, ``"Cyrillic"``, ``"Han"``, ...)."""
    counts = script_counts(text)
    if not counts:
        return None
    if counts.get("Hiragana", 0) + counts.get("Katakana", 0) > 0 and "Han" in counts:
        return "Japanese"
    return counts.most_common(1)[0][0]


def _ws(words: str) -> set[str]:
    return set(words.split(" "))


_STOPWORDS: dict[str, set[str]] = {
    "en": _ws("the and is are of to in that it for with was you this what"),
    "es": _ws("el la de que y en los las es por una para con del qué"),
    "fr": _ws("le la les de et est des une un que pour dans pas du qui"),
    "de": _ws("der die das und ist nicht ein eine zu mit den ich sie es was"),
    "it": _ws("il di che e la è per non una sono gli del della con cosa"),
    "pt": _ws("o a de que e do da em um uma para não os com é"),
    "nl": _ws("de het een en van is dat niet ik je op te zijn met wat"),
    "tr": _ws("ve bir bu da de için ne mi ile çok olarak gibi değil"),
    "id": _ws("yang dan di ini itu dengan untuk tidak dari ada apa saya"),
}  # fmt: skip

_SCRIPT_LANG = {
    "Hangul": "ko", "Japanese": "ja", "Hiragana": "ja", "Katakana": "ja", "Han": "zh",
    "Greek": "el", "Hebrew": "he", "Devanagari": "hi", "Bengali": "bn", "Tamil": "ta",
    "Telugu": "te", "Gujarati": "gu", "Gurmukhi": "pa", "Kannada": "kn", "Malayalam": "ml",
    "Thai": "th", "Armenian": "hy", "Georgian": "ka", "Ethiopic": "am", "Sinhala": "si",
    "Khmer": "km", "Lao": "lo", "Myanmar": "my",
}  # fmt: skip


def detect_language(text: str) -> str:
    """Lightweight language id: script first, then stopword voting for Latin script.

    Returns an ISO-639-1 code, a script name for unknown Latin languages (``"Latin"``),
    or ``"und"`` when the text has no letters.
    """
    script = detect_script(text)
    if script is None:
        return "und"
    if script == "Cyrillic":
        return "uk" if any(ch in text for ch in "іїєґІЇЄҐ") else "ru"
    if script == "Arabic":
        return "fa" if any(ch in text for ch in "پچژگ") else "ar"
    if script != "Latin":
        return _SCRIPT_LANG.get(script, script)
    words = [w.strip(".,;:!?¿¡\"'()").lower() for w in text.split()]
    votes = {lang: sum(1 for w in words if w in sw) for lang, sw in _STOPWORDS.items()}
    best = max(votes, key=lambda k: votes[k])
    return best if votes[best] > 0 else "Latin"


def _lang_equal(a: str, b: str, compare: str) -> bool:
    if compare == "script":
        return _lang_script(a) == _lang_script(b)
    return a.lower() == b.lower()


def _lang_script(code: str) -> str:
    rev = {v: k for k, v in _SCRIPT_LANG.items()}
    if code in ("ru", "uk"):
        return "Cyrillic"
    if code in ("ar", "fa"):
        return "Arabic"
    if code in _STOPWORDS or code == "Latin":
        return "Latin"
    return rev.get(code, code)


def _meaning(data: Any) -> dict[str, Any]:
    d = require_keys("score")(data)
    d["score"] = as_float(d["score"])
    return d


class MultilingualConsistency(JudgedMetric):
    """Is the answer in the same language as the question (or ``expected_language`` /
    ``metadata["expected_language"]``)?  ``compare="language"`` (default) or
    ``"script"``.  With an ``llm`` and a reference, the judge also rates meaning
    equivalence to the reference (cross-lingual) and the score is their product."""

    name = "multilingual_consistency"
    judge_required = False

    def __init__(
        self,
        llm: Any = None,
        *,
        expected_language: str | None = None,
        compare: str = "language",
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(llm, threshold=threshold)
        if compare not in ("language", "script"):
            raise ValueError("compare must be 'language' or 'script'")
        self.expected_language = expected_language
        self.compare = compare

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        if not sample.response:
            raise DatasetError("MultilingualConsistency needs sample.response")
        expected = self.expected_language or sample.metadata.get("expected_language")
        if expected is None:
            if not sample.user_input:
                raise DatasetError("Need user_input or expected_language")
            expected = detect_language(sample.user_input)
        got = detect_language(sample.response)
        lang_ok = _lang_equal(str(expected), got, self.compare)
        details: dict[str, Any] = {"expected_language": expected, "response_language": got}
        score = float(lang_ok)
        if self.judge is not None and sample.reference:
            data = yield JudgeCall(
                LLMJudge.build_prompt(
                    "Rate from 0 to 1 whether the response conveys the same meaning as the "
                    "reference answer, regardless of the language either is written in.",
                    {"Response": sample.response, "Reference": sample.reference},
                    '{"reason": "...", "score": <0..1>}',
                ),
                _meaning,
            )
            details["meaning_equivalence"] = data["score"]
            score *= data["score"]
        return self.result(
            score, reason=f"expected {expected}, got {got}", language_match=lang_ok, **details
        )


class TranslationQuality(JudgedMetric):
    """Translation quality vs ``reference``: chrF (default) or, with an ``llm``, a 0-10
    adequacy + fluency judgement — multiplied by a target-language check when
    ``target_language`` / ``metadata["target_language"]`` is given."""

    name = "translation_quality"
    judge_required = False

    def __init__(
        self,
        llm: Any = None,
        *,
        target_language: str | None = None,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(llm, threshold=threshold)
        self.target_language = target_language

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        sample.require("response", "reference")
        response, reference = sample.response or "", sample.reference or ""
        target = self.target_language or sample.metadata.get("target_language")
        details: dict[str, Any] = {"chrf": chrf(response, reference)}
        lang_factor = 1.0
        if target:
            got = detect_language(response)
            details["response_language"] = got
            lang_factor = float(_lang_equal(str(target), got, "language"))
        if self.judge is not None:
            data = yield JudgeCall(
                LLMJudge.build_prompt(
                    "Rate the translation from 0 to 10 for adequacy (meaning of the source "
                    "preserved, nothing added or lost) and fluency, using the reference "
                    "translation as a guide.",
                    {
                        "Source": sample.user_input or "",
                        "Translation": response,
                        "Reference translation": reference,
                    },
                    '{"reason": "...", "score": <0..10>}',
                ),
                lambda d: {**require_keys("score")(d), "score": as_float(d["score"], high=10)},
            )
            base = data["score"] / 10
            details["judge_score"] = base
            reason = data.get("reason")
        else:
            base = details["chrf"]
            reason = f"chrF={base:.3f}"
        return self.result(base * lang_factor, reason=reason, **details)
