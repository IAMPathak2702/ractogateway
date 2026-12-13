"""ListClassifierPipeline: response parsing/validation and an end-to-end run (no network)."""

from __future__ import annotations

import json
from enum import Enum
from typing import Any

import pytest

from ractogateway._models.chat import ChatConfig
from ractogateway.adapters.base import LLMResponse
from ractogateway.pipelines.list_classifier.pipeline import (
    ListClassifierPipeline,
    _parse_and_validate,
)

OPTIONS = ["Billing", "Technical", "Sales"]
OptionsEnum = Enum("OptionsEnum", {o: o for o in OPTIONS})  # type: ignore[misc]


def _parse(payload: Any, **overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        "options": OPTIONS,
        "options_enum": OptionsEnum,
        "selection_mode": "single",
        "include_confidence": False,
        "include_reasoning": False,
        "score_all": False,
        "case_sensitive": False,
        "confidence_threshold": None,
        "fuzzy_fallback": False,
    }
    kwargs.update(overrides)
    raw = payload if isinstance(payload, str) else json.dumps(payload)
    return _parse_and_validate(raw, **kwargs)


class TestParseAndValidate:
    def test_single_string_selection(self) -> None:
        assert _parse({"selected": "Billing"}) == (["Billing"], None, None, None, False)

    def test_single_mode_keeps_first_of_list(self) -> None:
        assert _parse({"selected": ["Sales", "Billing"]})[0] == ["Sales"]

    def test_multiple_mode_dedupes_and_keeps_order(self) -> None:
        out = _parse({"selected": ["Sales", "sales", "Billing"]}, selection_mode="multiple")
        assert out[0] == ["Sales", "Billing"]

    def test_json_inside_markdown_fence(self) -> None:
        assert _parse('```json\n{"selected": "Technical"}\n```')[0] == ["Technical"]

    @pytest.mark.parametrize(
        ("payload", "message"),
        [
            ("not json", "not valid JSON"),
            ([1, 2], "Expected a JSON object"),
            ({"other": 1}, "missing 'selected'"),
            ({"selected": 5}, "must be string or list"),
            ({"selected": []}, "is empty"),
            ({"selected": "Refunds"}, "does not match any option"),
        ],
    )
    def test_invalid_responses_raise(self, payload: Any, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            _parse(payload)

    def test_fuzzy_fallback_corrects_typos(self) -> None:
        selected, *_rest, fuzzy = _parse({"selected": "Biling"}, fuzzy_fallback=True)
        assert selected == ["Billing"] and fuzzy is True

    def test_case_sensitive_rejects_wrong_case(self) -> None:
        with pytest.raises(ValueError):
            _parse({"selected": "billing"}, case_sensitive=True)

    def test_single_confidence_is_clamped_and_defaulted(self) -> None:
        assert _parse({"selected": "Sales", "confidence": 1.7}, include_confidence=True)[1] == [
            1.0
        ]
        assert _parse({"selected": "Sales"}, include_confidence=True)[1] == [1.0]

    def test_multiple_confidences_padded(self) -> None:
        out = _parse(
            {"selected": ["Sales", "Billing"], "confidences": [0.4]},
            selection_mode="multiple",
            include_confidence=True,
        )
        assert out[1] == [0.4, 1.0]

    def test_threshold_filters_and_keeps_best_when_none_pass(self) -> None:
        payload = {"selected": ["Sales", "Billing"], "confidences": [0.9, 0.2]}
        out = _parse(
            payload, selection_mode="multiple", include_confidence=True, confidence_threshold=0.5
        )
        assert out[0] == ["Sales"] and out[1] == [0.9]
        out = _parse(
            payload, selection_mode="multiple", include_confidence=True, confidence_threshold=0.95
        )
        assert out[0] == ["Sales"] and out[1] == [0.9]

    def test_all_scores_case_insensitive_and_clamped(self) -> None:
        out = _parse(
            {"selected": "Sales", "all_scores": {"billing": 0.2, "Sales": 3}}, score_all=True
        )
        assert out[2] == {"Billing": 0.2, "Technical": 0.0, "Sales": 1.0}

    def test_reasoning(self) -> None:
        assert _parse({"selected": "Sales", "reasoning": " because "}, include_reasoning=True)[
            3
        ] == ("because")
        assert _parse({"selected": "Sales", "reasoning": "  "}, include_reasoning=True)[3] is None


class _Kit:
    def __init__(self, content: str) -> None:
        self.content = content
        self.configs: list[ChatConfig] = []

    def chat(self, config: ChatConfig) -> LLMResponse:
        self.configs.append(config)
        return LLMResponse(
            content=self.content, usage={"prompt_tokens": 5, "completion_tokens": 2}
        )


class TestListClassifierPipeline:
    def test_end_to_end_single(self) -> None:
        kit = _Kit('{"selected": "Billing", "confidence": 0.8}')
        result = ListClassifierPipeline(kit=kit, options=OPTIONS).run("I was charged twice")
        assert result.selected == ["Billing"]
        assert "Billing" in kit.configs[0].user_message or kit.configs[0].prompt is not None

    def test_end_to_end_bad_option_reported(self) -> None:
        kit = _Kit('{"selected": "Refunds"}')
        pipe = ListClassifierPipeline(kit=kit, options=OPTIONS, safe_mode=True)
        result = pipe.run("refund please")
        assert result.error is not None
