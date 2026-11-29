"""Amazon Bedrock kit tests — a fake bedrock-runtime client, no AWS calls."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest
from pydantic import BaseModel

from ractogateway import bedrock_developer_kit as bedrock
from ractogateway.adapters.base import ChatTurn, FinishReason
from ractogateway.adapters.bedrock_kit import (
    BedrockLLMKit,
    build_bedrock_content,
    build_bedrock_messages,
    wrap_bedrock_error,
)
from ractogateway.exceptions import (
    RactoGatewayAPIError,
    RactoGatewayAuthError,
    RactoGatewayTimeoutError,
)
from ractogateway.prompts.engine import RactoFile, RactoPrompt
from ractogateway.tools.registry import ToolRegistry


def _registry(*fns: Any) -> ToolRegistry:
    reg = ToolRegistry()
    for fn in fns:
        reg.register(fn)
    return reg


def _prompt() -> RactoPrompt:
    return RactoPrompt(
        role="You are a tester.",
        aim="Answer.",
        constraints=["Be brief."],
        tone="Neutral.",
        output_format="text",
    )


def _converse_response(
    text: str = "Hello!", *, stop: str = "end_turn", content: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": content or [{"text": text}]}},
        "stopReason": stop,
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }


class FakeBedrockClient:
    def __init__(
        self,
        responses: list[dict[str, Any]] | None = None,
        stream_events: list[dict[str, Any]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.responses = list(responses or [_converse_response()])
        self.stream_events = stream_events or []
        self.error = error
        self.calls: list[dict[str, Any]] = []
        self.invocations: list[dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return {"stream": iter(self.stream_events)}

    def invoke_model(self, **kwargs: Any) -> dict[str, Any]:
        self.invocations.append(kwargs)
        body = json.loads(kwargs["body"])
        if "texts" in body:
            payload: dict[str, Any] = {"embeddings": [[float(len(t))] for t in body["texts"]]}
        else:
            payload = {"embedding": [0.1, 0.2], "inputTextTokenCount": 3}
        return {"body": io.BytesIO(json.dumps(payload).encode())}


class FakeClientError(Exception):
    """Mimics botocore.exceptions.ClientError."""

    def __init__(self, code: str, status: int) -> None:
        super().__init__(f"An error occurred ({code})")
        self.response = {
            "Error": {"Code": code, "Message": "boom"},
            "ResponseMetadata": {"HTTPStatusCode": status},
        }


FakeClientError.__module__ = "botocore.exceptions"


# ---------------------------------------------------------------- request


class TestRequestBuilding:
    def test_basic_request_shape(self) -> None:
        adapter = BedrockLLMKit("amazon.nova-pro-v1:0", client=FakeBedrockClient())
        req = adapter._build_request(_prompt(), "Hi", temperature=0.3, max_tokens=100)
        assert req["modelId"] == "amazon.nova-pro-v1:0"
        assert req["system"][0]["text"].startswith("[ROLE]")
        assert req["messages"] == [{"role": "user", "content": [{"text": "Hi"}]}]
        assert req["inferenceConfig"] == {"maxTokens": 100, "temperature": 0.3}

    def test_sampling_and_stop_params(self) -> None:
        adapter = BedrockLLMKit("meta.llama3-70b-instruct-v1:0", client=FakeBedrockClient())
        req = adapter._build_request(_prompt(), "Hi", top_p=0.9, top_k=40, stop="END")
        assert req["inferenceConfig"]["topP"] == 0.9
        assert req["inferenceConfig"]["stopSequences"] == ["END"]
        assert req["additionalModelRequestFields"] == {"top_k": 40}

    def test_tools_and_tool_choice(self) -> None:
        def get_weather(city: str) -> str:
            """Get the weather."""
            return city

        adapter = BedrockLLMKit(client=FakeBedrockClient())
        req = adapter._build_request(
            _prompt(), "Hi", tools=_registry(get_weather), tool_choice={"auto": {}}
        )
        spec = req["toolConfig"]["tools"][0]["toolSpec"]
        assert spec["name"] == "get_weather"
        assert spec["inputSchema"]["json"]["properties"]["city"]["type"] == "string"
        assert req["toolConfig"]["toolChoice"] == {"auto": {}}

    def test_prompt_caching_and_guardrails(self) -> None:
        adapter = BedrockLLMKit(
            client=FakeBedrockClient(),
            guardrail_config={"guardrailIdentifier": "gr", "guardrailVersion": "1"},
        )
        req = adapter._build_request(_prompt(), "Hi", prompt_caching=True)
        assert req["system"][-1] == {"cachePoint": {"type": "default"}}
        assert req["guardrailConfig"]["guardrailIdentifier"] == "gr"

    def test_legacy_claude_thinking_forces_temperature_1(self) -> None:
        adapter = BedrockLLMKit(
            "us.anthropic.claude-sonnet-4-5-20250929-v1:0", client=FakeBedrockClient()
        )
        req = adapter._build_request(
            _prompt(), "Hi", native_thinking=True, thinking_budget=2000, max_tokens=8000
        )
        assert req["additionalModelRequestFields"]["thinking"] == {
            "type": "enabled",
            "budget_tokens": 2000,
        }
        assert req["inferenceConfig"]["temperature"] == 1.0

    def test_thinking_budget_clamped_below_max_tokens(self) -> None:
        adapter = BedrockLLMKit(
            "anthropic.claude-haiku-4-5-20251001-v1:0", client=FakeBedrockClient()
        )
        req = adapter._build_request(
            _prompt(), "Hi", native_thinking=True, thinking_budget=50_000, max_tokens=4096
        )
        assert req["additionalModelRequestFields"]["thinking"]["budget_tokens"] == 4095

    def test_current_claude_omits_temperature_and_uses_adaptive(self) -> None:
        adapter = BedrockLLMKit("anthropic.claude-opus-5-5", client=FakeBedrockClient())
        req = adapter._build_request(_prompt(), "Hi", native_thinking=True, top_p=0.5)
        assert "temperature" not in req["inferenceConfig"]
        assert "topP" not in req["inferenceConfig"]
        assert req["additionalModelRequestFields"]["thinking"]["type"] == "adaptive"

    def test_unknown_kwargs_pass_through(self) -> None:
        adapter = BedrockLLMKit(client=FakeBedrockClient())
        req = adapter._build_request(_prompt(), "Hi", requestMetadata={"team": "ml"})
        assert req["requestMetadata"] == {"team": "ml"}

    def test_partial_credentials_rejected(self) -> None:
        with pytest.raises(ValueError):
            BedrockLLMKit(aws_access_key_id="AKIA...")

    def test_blank_model_rejected(self) -> None:
        with pytest.raises(ValueError):
            BedrockLLMKit("  ")


class TestHistorySanitising:
    def test_alternation_merging_and_system_hoisting(self) -> None:
        history: list[ChatTurn] = [
            {"role": "assistant", "content": "Hello, how can I help?"},
            {"role": "system", "content": "Be extra polite."},
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
            {"role": "assistant", "content": "   "},
            {"role": "user", "content": "c"},
        ]
        msgs, extra_system = build_bedrock_messages(history, [{"text": "now"}])
        assert extra_system == ["Be extra polite."]
        roles = [m["role"] for m in msgs]
        assert roles == ["user", "assistant", "user"]
        # trailing user history merged with the current user turn
        assert msgs[-1]["content"] == [
            {"text": "a"},
            {"text": "b"},
            {"text": "c"},
            {"text": "now"},
        ]

    def test_system_history_reaches_system_prompt(self) -> None:
        adapter = BedrockLLMKit(client=FakeBedrockClient())
        req = adapter._build_request(
            _prompt(), "Hi", history=[{"role": "system", "content": "Extra rule."}]
        )
        assert req["system"][1] == {"text": "Extra rule."}


class TestAttachments:
    def test_image_document_video_text(self) -> None:
        files = [
            RactoFile.from_bytes(b"\x89PNG", "image/png", "chart.png"),
            RactoFile.from_bytes(b"%PDF", "application/pdf", "report (final).v2.pdf"),
            RactoFile.from_bytes(b"%PDF", "application/pdf", "report (final).v2.pdf"),
            RactoFile.from_bytes(b"\x00", "video/mp4", "clip.mp4"),
            RactoFile.from_bytes(b"col\n1", "text/x-custom", "data.custom"),
        ]
        blocks = build_bedrock_content("Describe", files)
        assert blocks[0] == {"image": {"format": "png", "source": {"bytes": b"\x89PNG"}}}
        names = [blocks[1]["document"]["name"], blocks[2]["document"]["name"]]
        assert names[0] == "report (final)-v2"
        assert names[0] != names[1]  # Bedrock requires unique names
        assert blocks[3]["video"]["format"] == "mp4"
        assert blocks[4] == {"text": "col\n1"}
        assert blocks[-1] == {"text": "Describe"}

    def test_unsupported_binary_raises(self) -> None:
        with pytest.raises(ValueError, match="cannot accept"):
            build_bedrock_content("x", [RactoFile.from_bytes(b"\x00", "application/zip", "a.zip")])

    def test_document_name_fallback(self) -> None:
        blocks = build_bedrock_content("x", [RactoFile.from_bytes(b"x", "text/csv", "@@@.csv")])
        assert blocks[0]["document"]["name"] == "document-1"


# ------------------------------------------------------------- responses


class TestNormalise:
    def test_text_usage_and_json(self) -> None:
        adapter = BedrockLLMKit(client=FakeBedrockClient([_converse_response('{"a": 1}')]))
        res = adapter.run(_prompt(), "Hi")
        assert res.content == '{"a": 1}'
        assert res.parsed == {"a": 1}
        assert res.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    def test_tool_use_and_reasoning(self) -> None:
        content = [
            {"reasoningContent": {"reasoningText": {"text": "thinking...", "signature": "s"}}},
            {"toolUse": {"toolUseId": "t1", "name": "lookup", "input": {"q": "x"}}},
        ]
        adapter = BedrockLLMKit(
            client=FakeBedrockClient([_converse_response(stop="tool_use", content=content)])
        )
        res = adapter.run(_prompt(), "Hi")
        assert res.finish_reason is FinishReason.TOOL_CALL
        assert res.tool_calls[0].arguments == {"q": "x"}
        assert res.thinking == "thinking..."
        assert res.content is None

    @pytest.mark.parametrize(
        ("stop", "expected"),
        [
            ("max_tokens", FinishReason.LENGTH),
            ("guardrail_intervened", FinishReason.CONTENT_FILTER),
            ("content_filtered", FinishReason.CONTENT_FILTER),
            ("stop_sequence", FinishReason.STOP),
            ("something_new", FinishReason.STOP),
        ],
    )
    def test_finish_reasons(self, stop: str, expected: FinishReason) -> None:
        adapter = BedrockLLMKit(client=FakeBedrockClient([_converse_response(stop=stop)]))
        assert adapter.run(_prompt(), "Hi").finish_reason is expected


class TestErrors:
    @pytest.mark.parametrize(
        ("code", "status", "exc_type"),
        [
            ("AccessDeniedException", 403, RactoGatewayAuthError),
            ("ThrottlingException", 429, RactoGatewayAPIError),
            ("ValidationException", 400, RactoGatewayAPIError),
            ("ModelTimeoutException", 408, RactoGatewayTimeoutError),
        ],
    )
    def test_client_errors_mapped(self, code: str, status: int, exc_type: type) -> None:
        adapter = BedrockLLMKit(client=FakeBedrockClient(error=FakeClientError(code, status)))
        with pytest.raises(exc_type) as info:
            adapter.run(_prompt(), "Hi")
        if exc_type is RactoGatewayAPIError:
            assert info.value.status_code == status

    def test_builtin_errors_preserved(self) -> None:
        err = RuntimeError("programmer error")
        assert wrap_bedrock_error(err) is err


# ------------------------------------------------------------------ kit


class TestKit:
    def test_chat(self) -> None:
        client = FakeBedrockClient()
        kit = bedrock.Chat(client=client)
        res = kit.chat(bedrock.ChatConfig(user_message="Hi"))
        assert res.content == "Hello!"
        assert client.calls[0]["modelId"] == "amazon.nova-pro-v1:0"

    async def test_achat(self) -> None:
        kit = bedrock.Chat(client=FakeBedrockClient())
        res = await kit.achat(bedrock.ChatConfig(user_message="Hi"))
        assert res.content == "Hello!"

    def test_auto_execute_tools(self) -> None:
        calls: list[str] = []

        def lookup(q: str) -> str:
            """Look something up."""
            calls.append(q)
            return "42"

        tool_resp = _converse_response(
            stop="tool_use",
            content=[{"toolUse": {"toolUseId": "t1", "name": "lookup", "input": {"q": "x"}}}],
        )
        client = FakeBedrockClient([tool_resp, _converse_response("The answer is 42")])
        kit = bedrock.Chat(client=client)
        res = kit.chat(
            bedrock.ChatConfig(
                user_message="What?", tools=_registry(lookup), auto_execute_tools=True
            )
        )
        assert calls == ["x"]
        assert res.content == "The answer is 42"
        assert len(client.calls) == 2

    def test_response_model_validation(self) -> None:
        class Out(BaseModel):
            a: int

        kit = bedrock.Chat(client=FakeBedrockClient([_converse_response('{"a": 3}')]))
        res = kit.chat(bedrock.ChatConfig(user_message="Hi", response_model=Out))
        assert res.parsed == {"a": 3}

    def test_exact_cache_hit_skips_api(self) -> None:
        client = FakeBedrockClient()
        kit = bedrock.Chat(client=client, exact_cache=bedrock.ExactMatchCache())
        cfg = bedrock.ChatConfig(user_message="Hi")
        kit.chat(cfg)
        kit.chat(cfg)
        assert len(client.calls) == 1

    def test_auto_requires_router(self) -> None:
        with pytest.raises(ValueError):
            bedrock.Chat(model="auto")

    def test_non_chatconfig_rejected(self) -> None:
        with pytest.raises(TypeError):
            bedrock.Chat(client=FakeBedrockClient()).chat("hi")  # type: ignore[arg-type]

    def test_router_shares_client(self) -> None:
        client = FakeBedrockClient()
        router = bedrock.CostAwareRouter(
            [bedrock.RoutingTier(model="amazon.nova-micro-v1:0", max_score=100)]
        )
        kit = bedrock.Chat(model="auto", router=router, client=client)
        kit.chat(bedrock.ChatConfig(user_message="Hi"))
        assert client.calls[0]["modelId"] == "amazon.nova-micro-v1:0"


_STREAM_EVENTS: list[dict[str, Any]] = [
    {"messageStart": {"role": "assistant"}},
    {
        "contentBlockDelta": {
            "delta": {"reasoningContent": {"text": "hmm"}},
            "contentBlockIndex": 0,
        }
    },
    {
        "contentBlockDelta": {
            "delta": {"reasoningContent": {"signature": "sig"}},
            "contentBlockIndex": 0,
        }
    },
    {"contentBlockDelta": {"delta": {"text": "Hel"}, "contentBlockIndex": 1}},
    {"contentBlockDelta": {"delta": {"text": "lo"}, "contentBlockIndex": 1}},
    {
        "contentBlockStart": {
            "start": {"toolUse": {"toolUseId": "t1", "name": "f"}},
            "contentBlockIndex": 2,
        }
    },
    {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"x": '}}, "contentBlockIndex": 2}},
    {"contentBlockDelta": {"delta": {"toolUse": {"input": "1}"}}, "contentBlockIndex": 2}},
    {"contentBlockStop": {"contentBlockIndex": 2}},
    {"messageStop": {"stopReason": "tool_use"}},
    {"metadata": {"usage": {"inputTokens": 7, "outputTokens": 3, "totalTokens": 10}}},
]


class TestStreaming:
    def _check(self, chunks: list[Any]) -> None:
        final = chunks[-1]
        assert final.is_final
        assert final.accumulated_text == "Hello"
        assert final.accumulated_thinking == "hmm"
        assert final.finish_reason is FinishReason.TOOL_CALL
        assert final.tool_calls[0].arguments == {"x": 1}
        assert final.usage["prompt_tokens"] == 7
        assert any(c.is_thinking for c in chunks)
        assert sum(1 for c in chunks if c.is_final) == 1

    def test_stream(self) -> None:
        kit = bedrock.Chat(client=FakeBedrockClient(stream_events=_STREAM_EVENTS))
        self._check(list(kit.stream(bedrock.ChatConfig(user_message="Hi"))))

    async def test_astream(self) -> None:
        kit = bedrock.Chat(client=FakeBedrockClient(stream_events=_STREAM_EVENTS))
        chunks = [c async for c in kit.astream(bedrock.ChatConfig(user_message="Hi"))]
        self._check(chunks)

    def test_stream_without_metadata_still_finalises(self) -> None:
        events = [
            {"contentBlockDelta": {"delta": {"text": "x"}}},
            {"messageStop": {"stopReason": "end_turn"}},
        ]
        kit = bedrock.Chat(client=FakeBedrockClient(stream_events=events))
        chunks = list(kit.stream(bedrock.ChatConfig(user_message="Hi")))
        assert chunks[-1].is_final and chunks[-1].accumulated_text == "x"

    def test_stream_error_event_raises(self) -> None:
        events = [{"throttlingException": {"message": "slow down"}}]
        kit = bedrock.Chat(client=FakeBedrockClient(stream_events=events))
        with pytest.raises(RactoGatewayAPIError) as info:
            list(kit.stream(bedrock.ChatConfig(user_message="Hi")))
        assert info.value.status_code == 429

    async def test_astream_error_propagates(self) -> None:
        kit = bedrock.Chat(
            client=FakeBedrockClient(error=FakeClientError("AccessDeniedException", 403))
        )
        with pytest.raises(RactoGatewayAuthError):
            async for _ in kit.astream(bedrock.ChatConfig(user_message="Hi")):
                pass

    async def test_astream_early_break(self) -> None:
        kit = bedrock.Chat(client=FakeBedrockClient(stream_events=_STREAM_EVENTS))
        async for chunk in kit.astream(bedrock.ChatConfig(user_message="Hi")):
            assert chunk is not None
            break  # must not hang or leak an exception


class TestEmbeddings:
    def test_titan(self) -> None:
        client = FakeBedrockClient()
        kit = bedrock.Chat(client=client)
        res = kit.embed(bedrock.EmbeddingConfig(texts=["a", "b"], dimensions=256))
        assert [v.embedding for v in res.vectors] == [[0.1, 0.2], [0.1, 0.2]]
        assert res.usage["prompt_tokens"] == 6
        assert json.loads(client.invocations[0]["body"])["dimensions"] == 256

    def test_cohere_batches_of_96(self) -> None:
        client = FakeBedrockClient()
        kit = bedrock.Chat(client=client)
        texts = [f"t{i}" for i in range(100)]
        res = kit.embed(bedrock.EmbeddingConfig(texts=texts, model="cohere.embed-english-v3"))
        assert len(client.invocations) == 2
        assert [v.index for v in res.vectors] == list(range(100))

    async def test_aembed(self) -> None:
        kit = bedrock.Chat(client=FakeBedrockClient())
        res = await kit.aembed(bedrock.EmbeddingConfig(texts=["a"]))
        assert len(res.vectors) == 1


# --------------------------------------------------- per-model fallbacks


class _RejectingClient(FakeBedrockClient):
    """Rejects the first call with a ValidationException mentioning *feature*."""

    def __init__(self, feature: str, **kw: Any) -> None:
        super().__init__(**kw)
        self.feature = feature
        self.rejected = False

    def _maybe_reject(self, kwargs: dict[str, Any]) -> None:
        if not self.rejected and (self.feature != "system" or "system" in kwargs):
            self.rejected = True
            msg = {
                "system": "This model doesn't support system messages.",
                "stream": "This model doesn't support tool use in streaming mode.",
            }[self.feature]
            err = FakeClientError("ValidationException", 400)
            err.response["Error"]["Message"] = msg
            raise err

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        if self.feature == "system":
            self._maybe_reject(kwargs)
        return super().converse(**kwargs)

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        self._maybe_reject(kwargs)
        return super().converse_stream(**kwargs)


class TestModelFallbacks:
    def test_known_model_folds_system_proactively(self) -> None:
        adapter = BedrockLLMKit("mistral.mistral-7b-instruct-v0:2", client=FakeBedrockClient())
        req = adapter._build_request(_prompt(), "Hi")
        assert "system" not in req
        first = req["messages"][0]["content"][0]["text"]
        assert first.startswith("[Instructions]") and "[ROLE]" in first

    def test_reactive_system_fold_on_validation_error(self) -> None:
        client = _RejectingClient("system")
        res = BedrockLLMKit("some.new-model-v1:0", client=client).run(_prompt(), "Hi")
        assert res.content == "Hello!"
        assert "system" in client.calls[0] or client.rejected
        assert "system" not in client.calls[-1]

    def test_stream_falls_back_to_converse(self) -> None:
        client = _RejectingClient("stream", responses=[_converse_response("Plain!")])
        kit = bedrock.Chat(model="meta.llama3-8b-instruct-v1:0", client=client)
        chunks = list(kit.stream(bedrock.ChatConfig(user_message="Hi")))
        assert chunks[-1].is_final and chunks[-1].accumulated_text == "Plain!"
        assert chunks[-1].usage["total_tokens"] == 15


# ------------------------------------------- images / rerank / model listing


class _InvokeClient(FakeBedrockClient):
    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__()
        self.payload = payload

    def invoke_model(self, **kwargs: Any) -> dict[str, Any]:
        self.invocations.append(kwargs)
        return {"body": io.BytesIO(json.dumps(self.payload).encode())}


class TestImagesRerankDiscovery:
    def test_nova_canvas_body_and_decoding(self) -> None:
        import base64

        client = _InvokeClient({"images": [base64.b64encode(b"PNGDATA").decode()]})
        kit = bedrock.Chat(client=client)
        res = kit.generate_image(
            bedrock.ImageGenerationConfig(prompt="a cat", negative_prompt="dog", seed=7)
        )
        assert res.images == [b"PNGDATA"]
        body = json.loads(client.invocations[0]["body"])
        assert body["taskType"] == "TEXT_IMAGE"
        assert body["textToImageParams"] == {"text": "a cat", "negativeText": "dog"}
        assert body["imageGenerationConfig"]["seed"] == 7

    def test_stability_body(self) -> None:
        import base64

        client = _InvokeClient({"images": [base64.b64encode(b"X").decode()]})
        kit = bedrock.Chat(client=client)
        kit.generate_image(
            bedrock.ImageGenerationConfig(
                prompt="castle", model="stability.sd3-5-large-v1:0", aspect_ratio="16:9"
            )
        )
        body = json.loads(client.invocations[0]["body"])
        assert body == {"prompt": "castle", "output_format": "png", "aspect_ratio": "16:9"}

    def test_image_error_and_bad_payload(self) -> None:
        kit = bedrock.Chat(client=_InvokeClient({"error": "blocked by filter"}))
        with pytest.raises(ValueError, match="blocked"):
            kit.generate_image(bedrock.ImageGenerationConfig(prompt="x"))
        kit = bedrock.Chat(client=_InvokeClient({"images": ["not base64!!"]}))
        with pytest.raises(ValueError):
            kit.generate_image(bedrock.ImageGenerationConfig(prompt="x"))

    def test_rerank_sorts_and_ignores_bad_indices(self) -> None:
        payload = {
            "results": [
                {"index": 1, "relevance_score": 0.2},
                {"index": 0, "relevance_score": 0.9},
                {"index": 99, "relevance_score": 1.0},
            ]
        }
        client = _InvokeClient(payload)
        res = bedrock.Chat(client=client).rerank(
            bedrock.RerankConfig(query="q", documents=["a", "b"], top_n=5)
        )
        assert [r.document for r in res.results] == ["a", "b"]
        body = json.loads(client.invocations[0]["body"])
        assert body["top_n"] == 2 and body["api_version"] == 2

    def test_list_models(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class Control:
            def list_foundation_models(self, **kw: Any) -> dict[str, Any]:
                assert kw == {"byOutputModality": "TEXT"}
                return {
                    "modelSummaries": [
                        {
                            "modelId": "amazon.nova-pro-v1:0",
                            "providerName": "Amazon",
                            "inputModalities": ["TEXT", "IMAGE"],
                            "outputModalities": ["TEXT"],
                            "responseStreamingSupported": True,
                        }
                    ]
                }

            def list_inference_profiles(self, **kw: Any) -> dict[str, Any]:
                if "nextToken" in kw:
                    return {"inferenceProfileSummaries": [{"inferenceProfileId": "eu.x"}]}
                return {
                    "inferenceProfileSummaries": [{"inferenceProfileId": "us.x"}],
                    "nextToken": "t",
                }

        kit = bedrock.Chat(client=FakeBedrockClient())
        monkeypatch.setattr(kit._adapter, "make_control_client", Control)
        models = kit.list_models(output_modality="text")
        assert [m.model_id for m in models] == ["amazon.nova-pro-v1:0", "us.x", "eu.x"]
        assert models[0].streaming and models[1].is_inference_profile

    def test_embedding_variants(self) -> None:
        client = FakeBedrockClient()
        kit = bedrock.Chat(client=client)
        with pytest.raises(ValueError, match="fixed output size"):
            kit.embed(
                bedrock.EmbeddingConfig(
                    texts=["a"], model="amazon.titan-embed-text-v1", dimensions=256
                )
            )
        kit.embed(
            bedrock.EmbeddingConfig(
                texts=["a"], model="amazon.titan-embed-image-v1", dimensions=384
            )
        )
        body = json.loads(client.invocations[-1]["body"])
        assert body["embeddingConfig"] == {"outputEmbeddingLength": 384}
