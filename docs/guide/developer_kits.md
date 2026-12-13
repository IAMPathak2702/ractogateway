# Developer Kits

Developer kits provide a high-level, provider-specific interface with sync and
async parity across all six supported backends.

| Kit | Import alias | Backend | Default model | Credentials |
| --- | --- | --- | --- | --- |
| `OpenAIDeveloperKit` | `gpt` | OpenAI | `gpt-4o` | `OPENAI_API_KEY` |
| `GoogleDeveloperKit` | `gemini` | Google Gemini | `gemini-2.0-flash` | `GEMINI_API_KEY` |
| `AnthropicDeveloperKit` | `claude` | Anthropic Claude (API, Bedrock, Vertex AI, Foundry) | `claude-opus-5-5` | `ANTHROPIC_API_KEY` or cloud credentials |
| `BedrockDeveloperKit` | `bedrock` | Amazon Bedrock Converse API | `amazon.nova-pro-v1:0` | AWS credential chain |
| `OllamaDeveloperKit` | `local` | Local Ollama server | `llama3.2` | **None** |
| `HuggingFaceDeveloperKit` | `hf` | HF Inference API / TGI / vLLM | `meta-llama/Llama-3.2-3B-Instruct` | Optional `HF_TOKEN` |

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway import google_developer_kit as gemini
from ractogateway import anthropic_developer_kit as claude
from ractogateway import bedrock_developer_kit as bedrock
from ractogateway import ollama_developer_kit as local
from ractogateway import huggingface_developer_kit as hf
```

Or let a model string pick the kit (new in 0.4.0):

```python
import ractogateway as rg

kit = rg.get_kit("anthropic/claude-sonnet-5-5")       # AnthropicDeveloperKit
kit = rg.get_kit("groq/llama-3.3-70b-versatile")      # OpenAI kit + Groq preset
response = rg.chat("gpt-4o", "Hello")                 # one-shot call
```

See {doc}`gateway` for every prefix, including Azure OpenAI and the
OpenAI-compatible presets.

Every kit exposes the same six methods:

| Method | Returns |
| --- | --- |
| `chat(config)` | `LLMResponse` |
| `achat(config)` | `LLMResponse` (async) |
| `stream(config)` | `Iterator[StreamChunk]` |
| `astream(config)` | `AsyncIterator[StreamChunk]` |
| `embed(config)` | `EmbeddingResponse` |
| `aembed(config)` | `EmbeddingResponse` (async) |

> Anthropic does not offer a native embedding API.
> Ollama embeddings require a separate embedding model (e.g. `nomic-embed-text`).
> The Bedrock kit adds `generate_image()`, `rerank()` and `list_models()`; see {doc}`bedrock`.

## Shared constructor options

All kits accept the same middleware:

```python
kit = gpt.Chat(
    model="gpt-4o",
    default_prompt=prompt,        # used when ChatConfig.prompt is None
    exact_cache=ExactMatchCache(max_size=1000),
    semantic_cache=None,
    router=None,                  # CostAwareRouter, enables model="auto"
    truncator=None,               # TokenTruncator for long histories
    tracer=None,                  # RactoTracer (OpenTelemetry)
    metrics=None,                 # GatewayMetricsMiddleware (Prometheus)
    retry=None,                   # RetryPolicy: backoff on 429 / 5xx / timeouts (0.4.0)
)
```

`retry=RetryPolicy(...)` retries each provider call, so an auto tool loop
never re-runs tools that already ran.

Each kit keeps one provider SDK client and reuses it for every call (one
async client per event loop), so connections are pooled. Requests time out
after 300 seconds by default; change it with the
`RACTOGATEWAY_REQUEST_TIMEOUT` environment variable (seconds). For failover across providers, wrap
kits in `FallbackKit`; for guardrails and spend limits, wrap them in
`GuardedKit`. Both behave like a kit. See {doc}`gateway`.

## `LLMResponse` at a glance

| Field | Meaning |
| --- | --- |
| `content` | Response text (markdown fences stripped) |
| `parsed` | Parsed JSON object or array, when the text is JSON |
| `thinking` | Native reasoning text, where the provider exposes it |
| `tool_calls` | `ToolCallResult` list (`id`, `name`, `arguments`) |
| `finish_reason` | `stop`, `tool_call`, `length`, `content_filter` or `error` |
| `usage` | `prompt_tokens` (all input, cached included), `completion_tokens`, `total_tokens`; plus `cache_read_tokens`, `cache_write_tokens`, `reasoning_tokens` when reported |
| `cost_usd` | Estimated USD cost of the **whole call** (every retry and tool turn added up), prompt-cache discounts included; `0.0` for a cache hit; `None` when the model is not in the price table |
| `provider_calls` | How many requests were sent to the provider for this call (`1` normally, more with retries or tool turns, `0` for a cache hit) (0.4.2) |
| `cache_hit` | `True` when the answer came from `exact_cache` / `semantic_cache` (0.4.2) |
| `autofilled_fields` | Fields filled with placeholders because `allow_autofill=True`; empty otherwise (0.4.2) |
| `model` | Model that produced the response (0.4.0) |
| `raw` | The provider's original response object |

### Structured output when the model gets it wrong

With `response_model=MyModel`, the reply is checked against your model. If it
does not fit, the kit asks the model again (up to `max_validation_retries`),
showing it the errors and your original request. If it still does not fit,
`ResponseModelValidationError` is raised, so your code never receives a
made-up value.

If you would rather get a partial answer, set `allow_autofill=True`. Missing
**text, list and dict** fields are then filled with empty placeholders and
listed in `response.autofilled_fields`. Numbers and booleans are never
invented: a missing price or `is_approved` still raises.

*Changed in 0.4.2:* autofill used to be on by default and could fill numbers
(`0`) and booleans (`False`) silently.

## Errors

Every provider error is raised as one `RactoGatewayError` subclass, so you
never import a provider SDK just to catch errors:

| Exception | When |
| --- | --- |
| `RactoGatewayAuthError` | Missing or invalid credentials |
| `RactoGatewayTimeoutError` | The provider did not answer in time |
| `RactoGatewayAPIError` | Any other provider error; `.status_code` when known |
| `RactoGatewayRateLimitError` | HTTP 429 / throttling; `.retry_after` seconds when sent (0.4.0, subclass of `RactoGatewayAPIError`) |
| `RactoGatewayConnectionError` | Connection refused, reset or DNS failure (0.4.0, subclass of `RactoGatewayAPIError`) |
| `ResponseModelValidationError` | `response_model` validation still failed after `max_validation_retries` |

## `ChatConfig` at a glance

| Field | Purpose |
| --- | --- |
| `user_message` | The user turn |
| `prompt` | Per-request `RactoPrompt` (overrides `default_prompt`) |
| `history` | Previous `Message` turns |
| `temperature`, `max_tokens` | Sampling and length (omitted automatically for models that reject them) |
| `tools`, `auto_execute_tools`, `max_tool_turns` | Tool calling through `ToolRegistry` |
| `response_model`, `max_validation_retries` | Validated structured output |
| `allow_autofill` | Fill missing text/list/dict fields instead of raising (off by default, 0.4.2) |
| `cache_namespace` | Who the answer belongs to (user, tenant or conversation id); cached answers are only shared inside one namespace (0.4.2). See {doc}`cache` |
| `use_cache` | `False` skips the response caches for this call (0.4.2) |
| `attachments` | Images / PDFs as `RactoFile` |
| `chain_of_thought` | Prompted step-by-step reasoning (any model) |
| `native_thinking`, `thinking_budget` | Model-level thinking output |
| `reasoning_effort` | `"minimal"` … `"max"`, mapped per provider (new in 0.3.0) |
| `prompt_caching` | Provider prompt caching: Anthropic and Bedrock cache breakpoints; OpenAI and Gemini cache automatically (new in 0.4.0) |
| `extra` | Provider-specific request fields |

## Claude on Bedrock, Vertex AI and Foundry

`AnthropicDeveloperKit` can call Claude through a cloud platform and keep the
Anthropic request format (adaptive thinking, effort, prompt caching):

```python
from ractogateway import anthropic_developer_kit as claude

# Amazon Bedrock
kit = claude.Chat(model="claude-opus-5-5", platform="bedrock",
                  client_kwargs={"aws_region": "us-east-1"})

# Google Vertex AI
kit = claude.Chat(model="claude-sonnet-5-5", platform="vertex",
                  client_kwargs={"project_id": "my-project", "region": "us-east5"})

# Microsoft Foundry
kit = claude.Chat(model="claude-sonnet-5-5", platform="foundry",
                  client_kwargs={"resource": "my-foundry-resource"})
```

`client_kwargs` is passed straight to the Anthropic SDK client for that platform.
Use {doc}`bedrock` instead when you want one interface for every Bedrock model
family (Nova, Llama, Mistral, ...), not only Claude.

## Model-aware request shaping

You can use current and older models with the same `ChatConfig`; the adapters
remove parameters a model rejects:

- **Anthropic**: Claude Opus/Sonnet 4.6+, Claude 5.x and Fable get adaptive thinking
  and no `temperature`/`top_p`/`top_k`. `refusal` maps to `FinishReason.CONTENT_FILTER`.
- **OpenAI**: o-series and GPT-5+ models get `max_completion_tokens` and no `temperature`.
- **Gemini**: 3+ uses `thinking_level`, 2.x uses `thinking_budget`.

## Local Model Kits

See the dedicated guides for setup and usage:

- {doc}`ollama`: zero-config local inference with Ollama
- {doc}`huggingface`: HuggingFace cloud + TGI / vLLM local servers

## Detailed API

Use these pages for full class/method signatures and docstrings:

- {doc}`../api/openai_kit`
- {doc}`../api/google_kit`
- {doc}`../api/anthropic_kit`
- {doc}`../api/bedrock_kit`
- {doc}`../api/factory`, {doc}`../api/reliability`, {doc}`../api/guardrails` (0.4.0)
- {doc}`../api/modules/index` (all modules, auto-generated)
