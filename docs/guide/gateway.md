# Gateway: Reliability, Cost and the HTTP Proxy

*New in 0.4.0.*

These features turn RactoGateway from a set of provider kits into a gateway:
pick a model with one string, survive provider outages, see what each call
costs, cap spending, filter what goes in and out, and serve every provider
behind one OpenAI-compatible URL.

| Feature | Use it when |
| --- | --- |
| [`get_kit` / `rg.chat`](#one-string-model-selection) | You want `"anthropic/claude-sonnet-5-5"` instead of choosing a kit class |
| [`RetryPolicy`](#retries) | Rate limits (429), 5xx errors, timeouts or dropped connections |
| [`FallbackKit`](#fallback-across-providers) | One provider is down; answer from the next |
| [`cost_usd`](#cost-on-every-response) | You need the price of each call |
| [`prompt_caching`](#prompt-caching) | The same long system prompt is sent repeatedly |
| [`GuardedKit`](#guardrails) | PII must not reach the provider; prompt injection must be blocked |
| [`SpendBudget`](#spend-budgets) | Each user or team gets a USD limit per day |
| [`ractogateway serve`](#openai-compatible-http-proxy) | Non-Python apps should use all providers through one URL |
| [`ractogateway chat`](#command-line) | Quick calls from the terminal or a shell pipeline |

## One-string model selection

```python
import ractogateway as rg

kit = rg.get_kit("anthropic/claude-sonnet-5-5")     # AnthropicDeveloperKit
kit = rg.get_kit("gpt-4o")                          # provider inferred: openai
kit = rg.get_kit("groq/llama-3.3-70b-versatile")    # OpenAI-compatible preset

response = rg.chat("openai/gpt-4o", "Explain Python generators.", temperature=0.2)
print(response.content, response.cost_usd)
```

Keyword arguments that are `ChatConfig` fields (`temperature`, `max_tokens`,
`response_model` ...) go to the call. Everything else (`api_key`,
`default_prompt`, `retry`, `exact_cache` ...) goes to the kit constructor.

| Prefix | Kit | Credentials |
| --- | --- | --- |
| `openai/` | `OpenAIDeveloperKit` | `OPENAI_API_KEY` |
| `anthropic/`, `claude/` | `AnthropicDeveloperKit` | `ANTHROPIC_API_KEY` |
| `google/`, `gemini/` | `GoogleDeveloperKit` | `GEMINI_API_KEY` |
| `bedrock/` | `BedrockDeveloperKit` | AWS credential chain |
| `ollama/` | `OllamaDeveloperKit` | none (local) |
| `huggingface/`, `hf/` | `HuggingFaceDeveloperKit` | `HF_TOKEN` |
| `azure/<deployment>` | OpenAI kit, Azure v1 API | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` |
| `groq/`, `mistral/`, `deepseek/`, `xai/`, `openrouter/`, `together/`, `fireworks/`, `perplexity/`, `cerebras/` | OpenAI kit with the provider's base URL | `<PROVIDER>_API_KEY` |

`ractogateway providers` prints this list. Hugging Face model ids contain a
slash, so they always need the prefix: `hf/meta-llama/Llama-3.2-3B-Instruct`.

## Retries

Every kit takes `retry=`. Retries happen around each provider call, so a
tool loop never re-runs tools that already ran.

```python
from ractogateway import RetryPolicy
from ractogateway import anthropic_developer_kit as claude

kit = claude.Chat(retry=RetryPolicy(max_attempts=4, initial_delay=0.5, max_delay=20))
```

Retried: `RactoGatewayRateLimitError` (429), `RactoGatewayTimeoutError`,
`RactoGatewayConnectionError`, and `RactoGatewayAPIError` with status 408,
409, 425, 500, 502, 503, 504 or 529. Not retried: auth errors, other 4xx
errors, validation errors. The provider's `Retry-After` header wins over the
computed backoff (capped at `max_delay`). Waits use full jitter between 50%
and 100% of the backoff.

`RactoGatewayRateLimitError` and `RactoGatewayConnectionError` subclass
`RactoGatewayAPIError`, so existing `except RactoGatewayAPIError` blocks still
catch them.

## Fallback across providers

```python
from ractogateway import ChatConfig, FallbackKit, RetryPolicy

kit = FallbackKit(
    ["anthropic/claude-sonnet-5-5", "openai/gpt-5.5", "google/gemini-2.5-pro"],
    retry=RetryPolicy(max_attempts=2),   # retry each kit before moving on
    default_prompt=my_prompt,            # passed to kits built from strings
    on_fallback=lambda i, exc, j: log.warning("kit %d failed (%s), trying %d", i, exc, j),
)
response = kit.chat(ChatConfig(user_message="Hello"))
print(response.model)                    # which model answered
```

`FallbackKit` has the same methods as a kit (`chat`, `achat`, `stream`,
`astream`, `embed`, `aembed`), so it works anywhere a kit does: in RAG,
pipelines, agents or `GuardedKit`. Items can be kit instances or model
strings.

- Any `RactoGatewayError` moves the call on. Programming errors (`TypeError`,
  `KeyError` ...) are raised at once. Change this with `should_fallback=`.
- Streams fall back only before the first chunk. After output has started, an
  error is raised, because the caller has already seen partial text.
- `embed` uses only the kits that have embeddings (Anthropic has none).
- When every kit fails, `AllProvidersFailedError.errors` lists each failure.

## Cost on every response

`LLMResponse.cost_usd` is the estimated USD cost of the call. It includes
prompt-cache discounts and comes from `ractogateway.pricing.DEFAULT_COST_TABLE`.
It is `None`, never `0`, when the model is not in the table.

```python
response = kit.chat(config)
print(response.model, response.usage, response.cost_usd)
```

`usage` keys are the same for every provider: `prompt_tokens` (all input,
cached included), `completion_tokens`, `total_tokens`, and when reported,
`cache_read_tokens`, `cache_write_tokens` and `reasoning_tokens`.

Add or override prices for an adapter:

```python
from ractogateway import ModelPricing
from ractogateway.adapters.base import BaseLLMAdapter

BaseLLMAdapter.price_table = {
    "my-finetune": ModelPricing(input_per_million=1.0, output_per_million=4.0,
                                cache_read_per_million=0.1),
}
```

Without explicit cache rates, the provider's usual multipliers apply:
Anthropic read 0.1x and write 1.25x, Gemini read 0.25x, others read 0.5x.

## Prompt caching

```python
config = ChatConfig(user_message="...", prompt=long_prompt, prompt_caching=True)
```

| Provider | Effect of `prompt_caching=True` |
| --- | --- |
| Anthropic | Cache breakpoints after the system prompt and the tool list |
| Bedrock | `cachePoint` blocks after the system prompt and tools |
| OpenAI, Gemini | No change needed; long prefixes are cached automatically |

Cached tokens show up in `usage["cache_read_tokens"]` for every provider, and
`cost_usd` bills them at the cache rate. The older spelling
`extra={"prompt_caching": True}` still works.

## Guardrails

```python
from ractogateway import GuardedKit
from ractogateway.guardrails import (
    KeywordGuard, MaxLengthGuard, PIIRedactor, PromptInjectionGuard,
)

kit = GuardedKit(
    base_kit,
    guardrails=[
        MaxLengthGuard(20_000),
        PromptInjectionGuard(),
        PIIRedactor(),                                        # input only by default
        KeywordGuard(["Project Falcon"], action="redact", stages=("output",)),
    ],
)
kit.chat(ChatConfig(user_message="Mail jane@example.com"))
# the provider receives: "Mail [EMAIL]"
```

| Guard | Default action | Detects |
| --- | --- | --- |
| `PIIRedactor` | redact | EMAIL, CREDIT_CARD (Luhn-checked), SSN, IBAN, IP_ADDRESS, PHONE |
| `PromptInjectionGuard` | block | "ignore previous instructions", system-prompt extraction, role-markup tokens, jailbreak phrasing |
| `KeywordGuard` | block | Listed words or phrases (whole-word, case-insensitive) |
| `RegexGuard` | block | A custom pattern |
| `MaxLengthGuard` | block | Text longer than N characters |
| `JSONOutputGuard` | block | Responses that are not valid JSON |
| `CustomGuard` | your function | Anything: return new text, `True` to allow or `False` to block |

A block raises `GuardrailViolation` (with `.guard`, `.stage`, `.findings`)
before the provider is called. Input guards also run on `history`. Streams
get input guards only, because output guards need the whole answer.

`PromptInjectionGuard` is a fast, offline pattern matcher. It catches common
phrasings, not every attack. Give tools the least privilege they need.

## Spend budgets

```python
from ractogateway import GuardedKit, SpendBudget

kit = GuardedKit(base_kit, budget=SpendBudget(max_usd=5.0, window_seconds=86_400))
kit.chat(config, user_id="alice")      # BudgetExceededError once alice spends $5 in 24 h
```

The budget is checked before each call and charged with `cost_usd` after it.
Use `per_user=False` for one shared budget. The default store is in-process.
For several workers, pass `store=` an object with `add(key, amount, window)`
and `total(key, window)`, for example one backed by Redis.

## OpenAI-compatible HTTP proxy

```bash
pip install "ractogateway[server,openai,anthropic]"
ractogateway serve --port 8000 \
  --model smart=anthropic/claude-sonnet-5-5,openai/gpt-5.5 \
  --model fast=groq/llama-3.3-70b-versatile \
  --api-key sk-team-123 --pii --block-injection --budget-usd-per-day 20
```

Any OpenAI SDK, in any language, now reaches every provider:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="sk-team-123")
client.chat.completions.create(model="smart", messages=[{"role": "user", "content": "Hi"}])
```

| Endpoint | Notes |
| --- | --- |
| `POST /v1/chat/completions` | JSON or SSE streaming (`stream: true`, `stream_options.include_usage`), `response_format` json_object / json_schema, base64 `data:` images, `reasoning_effort` |
| `POST /v1/embeddings` | String or list input, `dimensions` |
| `GET /v1/models` | Configured aliases |
| `GET /health` | Liveness probe (no auth) |

- An alias with several comma-separated models is a fallback chain.
- Only configured aliases are accepted by default (`allow_any_model: false`).
  `--allow-any-model` also accepts any `provider/model` string.
- With `--api-key`, the client identity used for budgets comes from the key;
  the request body's `user` field cannot change it.
- Bodies over `max_body_bytes` (1 MB) get 413; non-streaming requests time out
  after `request_timeout_s` (300 s) with 504; `max_requests_per_minute` adds a
  per-client request limit.
- Upstream (5xx) errors return a generic message, so provider error text does
  not reach clients.
- Responses add `ractogateway.cost_usd` beside the standard fields.
- Upstream errors map to OpenAI error codes: 429 for rate limits and budgets,
  400 for guardrail blocks, 404 for unknown models, 502 when every provider
  failed, 504 for timeouts.
- Tool calling is not proxied yet. Call the Python kits directly for tools.
- Remote image URLs are refused, so clients cannot make the gateway fetch
  arbitrary addresses. Send images as base64 `data:` URLs.
- Serving on a non-local address without `--api-key` prints a warning.

Settings can also come from a file (`--config gateway.json`, or YAML with
PyYAML installed):

```json
{
  "models": {"smart": ["anthropic/claude-sonnet-5-5", "openai/gpt-5.5"]},
  "allow_any_model": false,
  "api_keys": ["sk-team-123"],
  "retry_attempts": 3,
  "prompt_caching": true,
  "pii_redaction": true,
  "block_prompt_injection": true,
  "max_input_chars": 50000,
  "budget_usd_per_day": 20.0
}
```

From Python: `ractogateway.server.create_app(config, kits={...})` returns the
ASGI app (mount it, or test it with Starlette's `TestClient`), and
`serve(config, host=..., port=...)` runs it with Uvicorn.

## Command line

```bash
ractogateway chat anthropic/claude-sonnet-5-5 "Explain Python generators"
git diff | ractogateway chat openai/gpt-4o --system "Review this diff" --stream
ractogateway chat gpt-4o-mini "2+2?" --json     # content, usage, cost_usd, finish_reason
ractogateway providers
ractogateway version
```

`python -m ractogateway` works the same way.

## Agents: handoffs and durable runs

See [Agent pipeline](pipelines/agent.md#multi-agent-handoffs) for
`make_agent_tool` (a supervisor delegating to specialist agents) and
`checkpoint_store=` / `resume()` (continue a crashed run without repeating
finished tool calls).
