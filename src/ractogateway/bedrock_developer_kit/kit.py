"""Amazon Bedrock Developer Kit — every Bedrock chat model behind one interface.

Usage::

    from ractogateway import bedrock_developer_kit as bedrock

    kit = bedrock.Chat(model="amazon.nova-pro-v1:0", region_name="us-east-1")
    response = kit.chat(bedrock.ChatConfig(user_message="Hello"))

    # Claude, Llama, Mistral, DeepSeek ... via cross-region inference profiles
    kit = bedrock.Chat(model="us.anthropic.claude-sonnet-4-5-20250929-v1:0")

    for chunk in kit.stream(bedrock.ChatConfig(user_message="Hello")):
        print(chunk.delta.text, end="", flush=True)

    vectors = kit.embed(bedrock.EmbeddingConfig(texts=["hello", "world"]))
"""

from __future__ import annotations

import asyncio
import base64
import json as _json
from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING, Any

from ractogateway._chat_pipeline import ChatPipelineMixin
from ractogateway._models.chat import ChatConfig
from ractogateway._models.embedding import EmbeddingConfig, EmbeddingResponse, EmbeddingVector
from ractogateway._models.stream import StreamChunk, StreamDelta
from ractogateway.adapters.base import FinishReason, ToolCallResult
from ractogateway.adapters.bedrock_kit import (
    DEFAULT_BEDROCK_MODEL,
    BedrockLLMKit,
    BedrockStreamState,
    raise_bedrock_error,
    wrap_bedrock_error,
)
from ractogateway.bedrock_developer_kit._models import (
    BedrockModelInfo,
    ImageGenerationConfig,
    ImageGenerationResponse,
    RerankConfig,
    RerankResponse,
    RerankResult,
)
from ractogateway.prompts.engine import RactoPrompt

if TYPE_CHECKING:
    from ractogateway.cache.exact_cache import ExactMatchCache
    from ractogateway.cache.semantic_cache import SemanticCache
    from ractogateway.resilience import RetryPolicy
    from ractogateway.routing.router import CostAwareRouter
    from ractogateway.telemetry.metrics import GatewayMetricsMiddleware
    from ractogateway.telemetry.tracer import RactoTracer
    from ractogateway.truncation.truncator import TokenTruncator

DEFAULT_BEDROCK_EMBEDDING_MODEL = "amazon.titan-embed-text-v2:0"
DEFAULT_BEDROCK_IMAGE_MODEL = "amazon.nova-canvas-v1:0"
DEFAULT_BEDROCK_RERANK_MODEL = "cohere.rerank-v3-5:0"
#: Hard cap on decoded image payloads (protects against a hostile/buggy endpoint).
_MAX_IMAGE_BYTES = 50 * 1024 * 1024
#: Cohere Embed on Bedrock accepts at most 96 texts per request.
_COHERE_BATCH = 96


class BedrockDeveloperKit(ChatPipelineMixin):
    """Amazon Bedrock developer kit — chat, streaming, embeddings and the
    full RactoGateway middleware stack.

    Parameters
    ----------
    model:
        Bedrock model ID, inference-profile ID (``us.…`` / ``eu.…`` /
        ``global.…``) or ARN. Use ``"auto"`` with a ``router``.
    region_name, aws_access_key_id, aws_secret_access_key, aws_session_token,
    profile_name, endpoint_url, boto_config:
        AWS connection settings — all optional; the standard AWS credential
        chain is used by default.
    client:
        Pre-built ``bedrock-runtime`` client (overrides connection settings).
    guardrail_config:
        Default Bedrock Guardrails config applied to every request.
    embedding_model:
        Default model for :meth:`embed` (Titan Text Embeddings v2).
    default_prompt, exact_cache, semantic_cache, router, truncator, tracer, metrics:
        Same as every other RactoGateway kit.
    """

    provider: str = "bedrock"

    def __init__(
        self,
        model: str = DEFAULT_BEDROCK_MODEL,
        *,
        region_name: str | None = None,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        aws_session_token: str | None = None,
        profile_name: str | None = None,
        endpoint_url: str | None = None,
        client: Any = None,
        boto_config: Any = None,
        guardrail_config: dict[str, Any] | None = None,
        embedding_model: str = DEFAULT_BEDROCK_EMBEDDING_MODEL,
        image_model: str = DEFAULT_BEDROCK_IMAGE_MODEL,
        rerank_model: str = DEFAULT_BEDROCK_RERANK_MODEL,
        default_prompt: RactoPrompt | None = None,
        exact_cache: ExactMatchCache | None = None,
        semantic_cache: SemanticCache | None = None,
        router: CostAwareRouter | None = None,
        truncator: TokenTruncator | None = None,
        tracer: RactoTracer | None = None,
        metrics: GatewayMetricsMiddleware | None = None,
        retry: RetryPolicy | None = None,
    ) -> None:
        if model == "auto" and router is None:
            raise ValueError(
                "model='auto' requires a CostAwareRouter.  "
                "Pass router=CostAwareRouter([...]) to the kit."
            )
        self._model = model
        self._embedding_model = embedding_model
        self._image_model = image_model
        self._rerank_model = rerank_model
        self._default_prompt = default_prompt
        self._exact_cache = exact_cache
        self._semantic_cache = semantic_cache
        self._router = router
        self._truncator = truncator
        self._tracer = tracer
        self._metrics = metrics
        self._retry = retry
        self._conn: dict[str, Any] = {
            "region_name": region_name,
            "aws_access_key_id": aws_access_key_id,
            "aws_secret_access_key": aws_secret_access_key,
            "aws_session_token": aws_session_token,
            "profile_name": profile_name,
            "endpoint_url": endpoint_url,
            "boto_config": boto_config,
            "guardrail_config": guardrail_config,
        }
        self._adapters: dict[str, BedrockLLMKit] = {}
        # One shared client for every model (boto3 clients are thread-safe).
        first = self._get_adapter(model if model != "auto" else DEFAULT_BEDROCK_MODEL, client)
        self._adapter = first

    # ------------------------------------------------------------------
    # Adapter pool
    # ------------------------------------------------------------------

    def _get_adapter(self, model: str, client: Any = None) -> BedrockLLMKit:
        if model not in self._adapters:
            shared = client
            if shared is None and self._adapters:
                shared = next(iter(self._adapters.values()))._make_client()
            self._adapters[model] = BedrockLLMKit(model=model, client=shared, **self._conn)
        adapter = self._adapters[model]
        adapter.retry_policy = self._retry
        return adapter

    @property
    def client(self) -> Any:
        """The underlying ``bedrock-runtime`` boto3 client."""
        return self._adapter._make_client()

    # ------------------------------------------------------------------
    # Resolution helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _run_kwargs(config: ChatConfig, *, first: bool) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "tools": config.tools,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "native_thinking": config.native_thinking,
            "thinking_budget": config.thinking_budget,
            "reasoning_effort": config.reasoning_effort,
            "prompt_caching": config.prompt_caching,
            **config.extra,
        }
        if first:
            kw["attachments"] = config.attachments
        return kw

    # ------------------------------------------------------------------
    # Telemetry helpers
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    def _chat_run_kwargs(self, config: ChatConfig) -> dict[str, Any]:
        """Same request context for the first call, validation retries and tool turns."""
        return self._run_kwargs(config, first=True)

    # ------------------------------------------------------------------
    # Stream
    # ------------------------------------------------------------------

    def _stream_events(self, request: Any, model: str) -> Iterator[StreamChunk]:
        """Converse ``converse_stream`` events -> chunks (always ends with a final chunk)."""
        adapter = self._get_adapter(model)
        state = BedrockStreamState()
        for event in adapter.iter_stream_events(request):
            chunk = self._process_bedrock_event(event, state)
            if chunk is not None:
                yield chunk
        if not state.final_emitted:
            yield self._final_chunk(state, raw=None)

    async def _astream_events(self, request: Any, model: str) -> AsyncIterator[StreamChunk]:
        """Async Converse stream (driven from a worker thread by the adapter)."""
        adapter = self._get_adapter(model)
        state = BedrockStreamState()
        async for event in adapter.aiter_stream_events(request):
            chunk = self._process_bedrock_event(event, state)
            if chunk is not None:
                yield chunk
        if not state.final_emitted:
            yield self._final_chunk(state, raw=None)

    def _wrap_stream_error(self, exc: Exception) -> Exception:
        """botocore-aware error mapping."""
        return wrap_bedrock_error(exc)

    # ------------------------------------------------------------------
    # Stream event processing
    # ------------------------------------------------------------------

    @staticmethod
    def _final_chunk(state: BedrockStreamState, raw: Any) -> StreamChunk:
        state.final_emitted = True
        tool_calls = _flush_tool_calls(state.tool_calls)
        finish = state.finish_reason
        if tool_calls and finish is FinishReason.STOP:
            finish = FinishReason.TOOL_CALL
        return StreamChunk(
            accumulated_text=state.text,
            accumulated_thinking=state.thinking,
            finish_reason=finish,
            tool_calls=tool_calls,
            usage=state.usage,
            is_final=True,
            raw=raw,
        )

    @staticmethod
    def _process_bedrock_event(
        event: dict[str, Any], state: BedrockStreamState
    ) -> StreamChunk | None:
        """Translate one Converse stream event into a :class:`StreamChunk`."""
        if state.final_emitted:
            return None

        if "contentBlockStart" in event:
            payload = event["contentBlockStart"]
            tool = (payload.get("start") or {}).get("toolUse")
            if not tool:
                return None
            idx = int(payload.get("contentBlockIndex", len(state.tool_calls)))
            state.tool_calls[idx] = {
                "id": str(tool.get("toolUseId", "")),
                "name": str(tool.get("name", "")),
                "args": "",
            }
            return StreamChunk(
                delta=StreamDelta(
                    tool_call_id=state.tool_calls[idx]["id"],
                    tool_call_name=state.tool_calls[idx]["name"],
                ),
                accumulated_text=state.text,
                accumulated_thinking=state.thinking,
                raw=event,
            )

        if "contentBlockDelta" in event:
            payload = event["contentBlockDelta"]
            delta = payload.get("delta") or {}
            if "text" in delta:
                text = delta["text"] or ""
                state.text += text
                return StreamChunk(
                    delta=StreamDelta(text=text),
                    accumulated_text=state.text,
                    accumulated_thinking=state.thinking,
                    raw=event,
                )
            if "toolUse" in delta:
                fragment = (delta["toolUse"] or {}).get("input", "") or ""
                idx = int(payload.get("contentBlockIndex", -1))
                if idx in state.tool_calls:
                    state.tool_calls[idx]["args"] += fragment
                return StreamChunk(
                    delta=StreamDelta(tool_call_args_fragment=fragment),
                    accumulated_text=state.text,
                    accumulated_thinking=state.thinking,
                    raw=event,
                )
            if "reasoningContent" in delta:
                thinking = (delta["reasoningContent"] or {}).get("text", "") or ""
                if not thinking:
                    return None  # signature / redacted fragments
                state.thinking += thinking
                return StreamChunk(
                    delta=StreamDelta(thinking=thinking),
                    accumulated_text=state.text,
                    accumulated_thinking=state.thinking,
                    is_thinking=True,
                    raw=event,
                )
            return None

        if "messageStop" in event:
            reason = (event["messageStop"] or {}).get("stopReason")
            state.finish_reason = BedrockLLMKit._map_finish_reason(reason)
            return None

        if "metadata" in event:
            state.usage = BedrockLLMKit._map_usage((event["metadata"] or {}).get("usage"))
            return BedrockDeveloperKit._final_chunk(state, raw=event)

        return None  # messageStart, contentBlockStop, unknown future events

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def embed(self, config: EmbeddingConfig) -> EmbeddingResponse:
        """Embed texts with Amazon Titan or Cohere Embed models on Bedrock."""
        model = config.model or self._embedding_model
        client = self.client
        try:
            if "cohere." in model:
                return self._embed_cohere(client, model, config)
            return self._embed_titan(client, model, config)
        except Exception as exc:
            raise_bedrock_error(exc)

    async def aembed(self, config: EmbeddingConfig) -> EmbeddingResponse:
        """Async embedding (boto3 call runs in a worker thread)."""
        return await asyncio.to_thread(self.embed, config)

    @staticmethod
    def _invoke_json(client: Any, model: str, body: dict[str, Any]) -> dict[str, Any]:
        response = client.invoke_model(
            modelId=model,
            body=_json.dumps(body),
            contentType="application/json",
            accept="application/json",
        )
        raw_body = response["body"]
        data = raw_body.read() if hasattr(raw_body, "read") else raw_body
        parsed = _json.loads(data)
        if not isinstance(parsed, dict):
            raise ValueError(f"Unexpected embedding response from {model!r}.")
        return parsed

    def _embed_titan(self, client: Any, model: str, config: EmbeddingConfig) -> EmbeddingResponse:
        vectors: list[EmbeddingVector] = []
        tokens = 0
        for i, text in enumerate(config.texts):
            body: dict[str, Any] = {"inputText": text}
            if config.dimensions is not None:
                if "titan-embed-image" in model:
                    body["embeddingConfig"] = {"outputEmbeddingLength": config.dimensions}
                elif "titan-embed-text-v1" in model or model.endswith("titan-embed-g1-text-02"):
                    raise ValueError(f"{model!r} has a fixed output size; omit dimensions.")
                else:
                    body["dimensions"] = config.dimensions
            body.update(config.extra)
            data = self._invoke_json(client, model, body)
            vectors.append(
                EmbeddingVector(index=i, text=text, embedding=list(data.get("embedding") or []))
            )
            tokens += int(data.get("inputTextTokenCount") or 0)
        usage = {"prompt_tokens": tokens, "total_tokens": tokens} if tokens else {}
        return EmbeddingResponse(vectors=vectors, model=model, usage=usage)

    def _embed_cohere(self, client: Any, model: str, config: EmbeddingConfig) -> EmbeddingResponse:
        vectors: list[EmbeddingVector] = []
        texts = config.texts
        for start in range(0, len(texts), _COHERE_BATCH):
            batch = texts[start : start + _COHERE_BATCH]
            body: dict[str, Any] = {"texts": batch, "input_type": "search_document"}
            if "embed-v4" in model:
                body["embedding_types"] = ["float"]
                if config.dimensions is not None:
                    body["output_dimension"] = config.dimensions
            body.update(config.extra)
            data = self._invoke_json(client, model, body)
            embeddings = data.get("embeddings") or []
            if isinstance(embeddings, dict):  # embedding_types=[...] response shape
                embeddings = embeddings.get("float") or next(iter(embeddings.values()), [])
            for offset, (text, emb) in enumerate(zip(batch, embeddings, strict=False)):
                vectors.append(EmbeddingVector(index=start + offset, text=text, embedding=emb))
        return EmbeddingResponse(vectors=vectors, model=model)

    # ------------------------------------------------------------------
    # Image generation
    # ------------------------------------------------------------------

    def generate_image(self, config: ImageGenerationConfig) -> ImageGenerationResponse:
        """Text-to-image with Nova Canvas, Titan Image Generator or Stability AI models."""
        model = config.model or self._image_model
        if "stability." in model:  # also matches us.stability.* profiles / ARNs
            body: dict[str, Any] = {"prompt": config.prompt, "output_format": "png"}
            if config.negative_prompt:
                body["negative_prompt"] = config.negative_prompt
            if config.seed is not None:
                body["seed"] = config.seed
            if config.aspect_ratio:
                body["aspect_ratio"] = config.aspect_ratio
        else:
            params: dict[str, Any] = {"text": config.prompt}
            if config.negative_prompt:
                params["negativeText"] = config.negative_prompt
            gen: dict[str, Any] = {
                "numberOfImages": config.number_of_images,
                "width": config.width,
                "height": config.height,
            }
            if config.seed is not None:
                gen["seed"] = config.seed
            if config.cfg_scale is not None:
                gen["cfgScale"] = config.cfg_scale
            if config.quality:
                gen["quality"] = config.quality
            body = {
                "taskType": "TEXT_IMAGE",
                "textToImageParams": params,
                "imageGenerationConfig": gen,
            }
        body.update(config.extra)
        try:
            data = self._invoke_json(self.client, model, body)
        except Exception as exc:
            raise_bedrock_error(exc)
        if data.get("error"):
            raise ValueError(f"[bedrock] {model}: {data['error']}")
        images: list[bytes] = []
        for b64 in data.get("images") or []:
            if not isinstance(b64, str) or len(b64) > _MAX_IMAGE_BYTES * 4 // 3 + 4:
                raise ValueError("Image payload missing or exceeds the size limit.")
            images.append(base64.b64decode(b64, validate=True))
        return ImageGenerationResponse(images=images, model=model, raw=data)

    async def agenerate_image(self, config: ImageGenerationConfig) -> ImageGenerationResponse:
        return await asyncio.to_thread(self.generate_image, config)

    # ------------------------------------------------------------------
    # Rerank
    # ------------------------------------------------------------------

    def rerank(self, config: RerankConfig) -> RerankResponse:
        """Rerank *documents* for *query* with Cohere Rerank / Amazon Rerank on Bedrock."""
        model = config.model or self._rerank_model
        top_n = min(config.top_n or len(config.documents), len(config.documents))
        body: dict[str, Any] = {
            "query": config.query,
            "documents": config.documents,
            "top_n": top_n,
        }
        if model.startswith("cohere.") or ".cohere." in model:
            body["api_version"] = 2
        body.update(config.extra)
        try:
            data = self._invoke_json(self.client, model, body)
        except Exception as exc:
            raise_bedrock_error(exc)
        results: list[RerankResult] = []
        for item in data.get("results") or []:
            idx = int(item.get("index", -1))
            if not 0 <= idx < len(config.documents):
                continue  # never trust an out-of-range index from the service
            results.append(
                RerankResult(
                    index=idx,
                    relevance_score=float(item.get("relevance_score", 0.0)),
                    document=config.documents[idx],
                )
            )
        results.sort(key=lambda r: r.relevance_score, reverse=True)
        return RerankResponse(results=results, model=model)

    async def arerank(self, config: RerankConfig) -> RerankResponse:
        return await asyncio.to_thread(self.rerank, config)

    # ------------------------------------------------------------------
    # Model discovery
    # ------------------------------------------------------------------

    def list_models(
        self,
        *,
        provider: str | None = None,
        output_modality: str | None = None,
        include_inference_profiles: bool = True,
    ) -> list[BedrockModelInfo]:
        """List foundation models (and cross-region inference profiles) in the region.

        ``output_modality`` is ``"TEXT"``, ``"IMAGE"`` or ``"EMBEDDING"``.
        Requires ``bedrock:ListFoundationModels`` (and
        ``bedrock:ListInferenceProfiles``) IAM permissions.
        """
        control = self._adapter.make_control_client()
        kw: dict[str, Any] = {}
        if provider:
            kw["byProvider"] = provider
        if output_modality:
            kw["byOutputModality"] = output_modality.upper()
        try:
            summaries = control.list_foundation_models(**kw).get("modelSummaries", [])
            models = [
                BedrockModelInfo(
                    model_id=m.get("modelId", ""),
                    provider=m.get("providerName", ""),
                    name=m.get("modelName", ""),
                    input_modalities=list(m.get("inputModalities") or []),
                    output_modalities=list(m.get("outputModalities") or []),
                    streaming=bool(m.get("responseStreamingSupported")),
                    inference_types=list(m.get("inferenceTypesSupported") or []),
                )
                for m in summaries
            ]
            if include_inference_profiles and hasattr(control, "list_inference_profiles"):
                token: str | None = None
                while True:
                    page = control.list_inference_profiles(
                        **({"nextToken": token} if token else {})
                    )
                    for prof in page.get("inferenceProfileSummaries", []):
                        models.append(
                            BedrockModelInfo(
                                model_id=prof.get("inferenceProfileId", ""),
                                name=prof.get("inferenceProfileName", ""),
                                inference_types=["INFERENCE_PROFILE"],
                                is_inference_profile=True,
                            )
                        )
                    token = page.get("nextToken")
                    if not token:
                        break
        except Exception as exc:
            raise_bedrock_error(exc)
        return models


def _flush_tool_calls(acc: dict[int, dict[str, Any]]) -> list[ToolCallResult]:
    results: list[ToolCallResult] = []
    for idx in sorted(acc):
        entry = acc[idx]
        try:
            args = _json.loads(entry["args"]) if entry["args"] else {}
        except _json.JSONDecodeError:
            args = {"_raw": entry["args"]}
        if not isinstance(args, dict):
            args = {"_raw": entry["args"]}
        results.append(ToolCallResult(id=entry["id"], name=entry["name"], arguments=args))
    return results
