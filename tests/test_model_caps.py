"""Model-capability detection and per-provider request shaping (no API calls)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ractogateway._model_caps import (
    anthropic_caps,
    anthropic_effort,
    gemini_uses_thinking_level,
    is_openai_reasoning_model,
    lookup_model,
    parse_claude_version,
)
from ractogateway._models.chat import ChatConfig
from ractogateway.adapters.anthropic_kit import AnthropicLLMKit
from ractogateway.adapters.base import FinishReason
from ractogateway.adapters.google_kit import GoogleLLMKit
from ractogateway.adapters.openai_kit import OpenAILLMKit
from ractogateway.anthropic_developer_kit.kit import AnthropicDeveloperKit
from ractogateway.prompts.engine import RactoPrompt
from ractogateway.telemetry._pricing import compute_cost
from ractogateway.truncation._models import TruncationConfig


def _prompt() -> RactoPrompt:
    return RactoPrompt(role="R.", aim="A.", constraints=["C."], tone="T.", output_format="text")


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-opus-5-5", ("opus", 5.5)),
        ("claude-fable-5-2", ("fable", 5.2)),
        ("claude-haiku-4-5-20251001", ("haiku", 4.5)),
        ("claude-opus-4-20250514", ("opus", 4.0)),
        ("claude-3-5-sonnet-20241022", ("sonnet", 3.5)),
        ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", ("sonnet", 4.5)),
        (
            "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-opus-4-6-v1",
            ("opus", 4.6),
        ),
        ("claude-opus-4-5@20251101", ("opus", 4.5)),
        ("gpt-4o", None),
    ],
)
def test_parse_claude_version(model: str, expected: tuple[str, float] | None) -> None:
    assert parse_claude_version(model) == expected


def test_anthropic_caps_tiers() -> None:
    assert not anthropic_caps("claude-opus-5-5").sampling_params
    assert not anthropic_caps("claude-fable-5-2").budget_thinking
    assert anthropic_caps("claude-sonnet-4-6").sampling_params
    assert anthropic_caps("claude-sonnet-4-6").adaptive_thinking
    assert anthropic_caps("claude-haiku-4-5").budget_thinking
    assert anthropic_caps("some-unknown-model").budget_thinking  # permissive default


def test_anthropic_effort_mapping() -> None:
    assert anthropic_effort(anthropic_caps("claude-opus-5-5"), "xhigh") == "xhigh"
    assert anthropic_effort(anthropic_caps("claude-sonnet-4-6"), "xhigh") == "high"
    assert anthropic_effort(anthropic_caps("claude-opus-4-5"), "max") == "high"
    assert anthropic_effort(anthropic_caps("claude-haiku-4-5"), "high") is None
    assert anthropic_effort(anthropic_caps("claude-opus-5-5"), "minimal") == "low"


@pytest.mark.parametrize(
    ("model", "reasoning"),
    [
        ("gpt-4o", False),
        ("gpt-4.1-mini", False),
        ("o1", True),
        ("o3-mini", True),
        ("o4-mini", True),
        ("gpt-5", True),
        ("gpt-5.5", True),
        ("gpt-5-chat-latest", False),
        ("gpt-6-astra", True),
    ],
)
def test_openai_reasoning_detection(model: str, reasoning: bool) -> None:
    assert is_openai_reasoning_model(model) is reasoning


def test_gemini_thinking_level_detection() -> None:
    assert gemini_uses_thinking_level("gemini-3.1-pro-preview")
    assert not gemini_uses_thinking_level("gemini-2.5-flash")


def test_lookup_model_tolerates_decorations() -> None:
    table = {"claude-sonnet-4-5-20250929": 1, "claude-opus-5-5": 2, "nova-pro": 3}
    assert lookup_model(table, "us.anthropic.claude-sonnet-4-5-20250929-v1:0") == 1
    assert lookup_model(table, "anthropic.claude-opus-5-5") == 2
    assert lookup_model(table, "global.amazon.nova-pro-v1:0") == 3
    assert lookup_model(table, "nope") is None


def test_pricing_and_context_tables() -> None:
    assert compute_cost("claude-opus-5-5", 1_000_000, 0) == pytest.approx(4.0)
    assert compute_cost("us.anthropic.claude-opus-4-6-v1", 1_000_000, 0) == pytest.approx(5.0)
    assert TruncationConfig().resolve_limit("claude-sonnet-5-5") == 1_000_000
    assert TruncationConfig().resolve_limit("us.amazon.nova-pro-v1:0") == 300_000


# ----------------------------------------------------------------- Anthropic


class TestAnthropicRequests:
    def test_current_model_drops_sampling_and_uses_adaptive(self) -> None:
        req = AnthropicLLMKit("claude-opus-5-5")._build_request(
            _prompt(), "Hi", temperature=0.2, native_thinking=True, top_p=0.9
        )
        assert "temperature" not in req and "top_p" not in req
        assert req["thinking"] == {"type": "adaptive", "display": "summarized"}

    def test_current_model_without_thinking_omits_param(self) -> None:
        req = AnthropicLLMKit("claude-sonnet-5-5")._build_request(_prompt(), "Hi")
        assert "thinking" not in req and "temperature" not in req

    def test_legacy_model_budget_thinking(self) -> None:
        req = AnthropicLLMKit("claude-haiku-4-5-20251001")._build_request(
            _prompt(), "Hi", native_thinking=True, thinking_budget=500, max_tokens=4096
        )
        assert req["thinking"] == {"type": "enabled", "budget_tokens": 1024}  # min 1024
        assert req["temperature"] == 1

    def test_legacy_model_keeps_temperature(self) -> None:
        req = AnthropicLLMKit("claude-haiku-4-5")._build_request(_prompt(), "Hi", temperature=0.4)
        assert req["temperature"] == 0.4

    def test_effort_goes_to_output_config(self) -> None:
        req = AnthropicLLMKit("claude-opus-5-5")._build_request(
            _prompt(), "Hi", reasoning_effort="high"
        )
        assert req["output_config"] == {"effort": "high"}

    def test_refusal_maps_to_content_filter(self) -> None:
        assert AnthropicLLMKit._map_finish_reason("refusal") is FinishReason.CONTENT_FILTER

    def test_invalid_platform(self) -> None:
        with pytest.raises(ValueError):
            AnthropicLLMKit(platform="azure-openai")

    def test_kit_passes_platform_to_adapters(self) -> None:
        kit = AnthropicDeveloperKit(
            model="anthropic.claude-opus-5-5",
            platform="bedrock",
            client_kwargs={"aws_region": "us-east-1"},
        )
        adapter = kit._get_adapter("anthropic.claude-opus-5-5")
        assert adapter.platform == "bedrock"
        assert adapter.client_kwargs == {"aws_region": "us-east-1"}

    def test_stream_input_tokens_from_message_start(self) -> None:
        start = SimpleNamespace(
            type="message_start", message=SimpleNamespace(usage=SimpleNamespace(input_tokens=12))
        )
        chunk = AnthropicDeveloperKit._process_anthropic_event(
            start, "", "", {}, set(), FinishReason.STOP, {}
        )
        assert chunk is not None and chunk.usage["prompt_tokens"] == 12
        delta = SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(input_tokens=None, output_tokens=5),
        )
        chunk2 = AnthropicDeveloperKit._process_anthropic_event(
            delta, "", "", {}, set(), FinishReason.STOP, chunk.usage
        )
        assert chunk2 is not None
        assert chunk2.usage == {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}


# -------------------------------------------------------------------- OpenAI


class TestOpenAIRequests:
    def test_reasoning_model_params(self) -> None:
        req = OpenAILLMKit("gpt-5.5")._build_request(
            _prompt(), "Hi", temperature=0.0, max_tokens=500, reasoning_effort="max"
        )
        assert "temperature" not in req and "max_tokens" not in req
        assert req["max_completion_tokens"] == 500
        assert req["reasoning_effort"] == "xhigh"

    def test_native_thinking_defaults_effort(self) -> None:
        req = OpenAILLMKit("o3")._build_request(_prompt(), "Hi", native_thinking=True)
        assert req["reasoning_effort"] == "high"

    def test_classic_model_unchanged(self) -> None:
        req = OpenAILLMKit("gpt-4o")._build_request(_prompt(), "Hi", temperature=0.3)
        assert req["temperature"] == 0.3 and req["max_tokens"] == 4096
        assert "reasoning_effort" not in req

    def test_malformed_tool_args_do_not_crash(self) -> None:
        tc = SimpleNamespace(id="1", function=SimpleNamespace(name="f", arguments="{bad"))
        msg = SimpleNamespace(content=None, tool_calls=[tc])
        resp = SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")], usage=None
        )
        out = OpenAILLMKit("gpt-4o")._normalise(resp)
        assert out.tool_calls[0].arguments == {"_raw": "{bad"}


# -------------------------------------------------------------------- Gemini


def _thinking_dict(cfg: dict[str, object]) -> dict[str, object]:
    tc = cfg["thinking_config"]
    if isinstance(tc, dict):
        return tc
    return {k: v for k, v in tc.model_dump().items() if v is not None}  # type: ignore[attr-defined]


class TestGeminiConfig:
    def test_gemini3_uses_level_not_budget(self) -> None:
        cfg = GoogleLLMKit("gemini-3.1-pro-preview")._build_config(
            native_thinking=True, thinking_budget=5000, reasoning_effort="low"
        )
        tc = _thinking_dict(cfg)
        assert tc.get("thinking_level") is not None
        assert "thinking_budget" not in tc
        assert tc["include_thoughts"] is True

    def test_gemini25_uses_budget(self) -> None:
        cfg = GoogleLLMKit("gemini-2.5-flash")._build_config(
            native_thinking=True, thinking_budget=5000
        )
        tc = _thinking_dict(cfg)
        assert tc["thinking_budget"] == 5000 and tc["include_thoughts"] is True

    def test_no_thinking_config_by_default(self) -> None:
        cfg = GoogleLLMKit("gemini-2.5-flash")._build_config()
        assert "thinking_config" not in cfg


def test_chatconfig_reasoning_effort_validation() -> None:
    assert ChatConfig(user_message="x", reasoning_effort="high").reasoning_effort == "high"
    with pytest.raises(ValueError):
        ChatConfig(user_message="x", reasoning_effort="extreme")  # type: ignore[arg-type]
