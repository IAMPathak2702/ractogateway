# Gateway: Reliability, Cost and the HTTP Proxy

*New in 0.4.0; behaviour below is as of 0.4.2.* Upgrading from 0.4.0? See
{doc}`whats_new_0_4_2` for what changed.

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

**What is retried:** errors that usually go away if you wait.

| Retried | Not retried |
| --- | --- |
| Rate limits (429, `RactoGatewayRateLimitError`) | Wrong or missing API key |
| Timeouts and dropped connections | Bad requests (400, 404, 409, 422 ...) |
| Server errors 408, 500, 502, 503, 504, 529 | Structured-output validation errors |

**How long it waits:** the delay doubles each time (`initial_delay`,
`multiplier`), up to `max_delay`, with random jitter (50% to 100% of the
delay) so many clients do not retry at the same moment. When the provider
sends `Retry-After`, that value is used instead. If `Retry-After` is longer
than `max_retry_after`, the error is raised at once instead of making your
request hang.

When a `RetryPolicy` is set, the provider SDK's own retries are switched off,
so a call is never retried twice over (SDK retries × your retries).

*Changed in 0.4.2:* 409 and 425 are no longer retried. Retrying them could
send the same write twice.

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

- **Only provider failures move the call on:** timeouts, dropped connections,
  rate limits, 5xx errors and auth errors (keys are per provider). Problems
  with the request itself (a 400, a guardrail block, a budget limit, a
  structured-output validation error) are raised at once, because another
  provider would fail the same way. Change this with `should_fallback=`, a
  function that takes the exception and returns `True` to fall back.
- **Circuit breaker:** after `breaker_threshold` (default 5) failures in a
  row, a kit is skipped for `breaker_cooldown` seconds (default 30), so your
  requests stop waiting on a provider that is down. Retries inside the kit
  stop as soon as the breaker opens. After the cool-down one test request
  goes through; if it works, the kit is used again. Set
  `breaker_threshold=0` to turn this off.
- Streams fall back only before the first chunk. After output has started, an
  error is raised, because the caller has already seen partial text.
- `embed` uses only the kits that have embeddings (Anthropic has none).
- When every kit fails, `AllProvidersFailedError.errors` lists each failure.

### One retry budget for the whole chain

Retries at every layer (the fallback chain, each kit's `RetryPolicy`, a
stream's pre-first-chunk retries) draw from **one shared `RetryBudget`** per
request. Without it, three kits each retrying three times would mean up to
nine extra provider calls for one request; with it, the request makes at most
`len(kits)` first attempts plus the budget.

```python
from ractogateway import FallbackKit, RetryBudget, RetryPolicy

kit = FallbackKit(
    ["anthropic/claude-sonnet-5-5", "openai/gpt-5.5"],
    retry=RetryPolicy(max_attempts=3),
    retry_budget=2,                     # at most 2 retries across the whole chain
)
# or a factory, to also cap total back-off time per request:
kit = FallbackKit(
    ["anthropic/claude-sonnet-5-5", "openai/gpt-5.5"],
    retry_budget=lambda: RetryBudget(3, max_wait_seconds=10),
)
```

The default budget is `retry.max_attempts - 1` (2 without a policy).
`retry_budget=None` turns sharing off (each layer uses its own policy).
Budgets nest safely: an inner kit cannot grant itself fresh retries inside an
outer budget. Use `ractogateway.resilience.retry_budget(...)` to apply one
budget to your own code paths.

*New in 0.4.3.*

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

**One call can be several provider requests.** A structured-output retry or
a tool round-trip is another request. Since 0.4.2, `usage` and `cost_usd` add
up *all* of them, and `response.provider_calls` says how many there were. A
cached answer has `cost_usd == 0.0`, `provider_calls == 0` and
`cache_hit == True`.

### Keeping prices current

Prices change more often than releases. The built-in table has an "as of"
date, and the library logs a warning once when it is more than 120 days old.
To fix prices without waiting for a release, point an environment variable
at a JSON file:

```bash
export RACTOGATEWAY_PRICE_TABLE=/etc/ractogateway/prices.json
```

```json
{
  "gpt-4o": {"input_per_million": 2.5, "output_per_million": 10.0},
  "my-finetune": {"input_per_million": 1.0, "output_per_million": 4.0,
                  "cache_read_per_million": 0.1}
}
```

Entries in the file replace or add to the built-in ones; everything else is
unchanged. A missing or invalid file logs a warning and the built-in prices
are used. In code, `ractogateway.pricing.load_price_table(path)` reads the
same format.

Add or override prices for an adapter in code:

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
| `PIIRedactor` | redact | EMAIL (also "jane at example dot com"), CREDIT_CARD (Luhn-checked), SSN, IBAN, IP_ADDRESS, PHONE (incl. +91); India: AADHAAR (checksum-verified), PAN, UPI_ID, PASSPORT |
| `PromptInjectionGuard` | block | "ignore previous instructions", system-prompt extraction, role-markup tokens, jailbreak phrasing; also in German / French / Spanish, spaced-out or leetspeak text (`1gn0re`), and base64-encoded payloads |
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

**How it works, step by step:**

1. Before the call, the budget *reserves* an estimate of its cost. Other
   requests running at the same time see that reservation, so a burst of 50
   parallel requests cannot all slip under a limit that only one of them
   fits. A call whose estimate does not fit in what is left is refused. The
   estimate is the highest cost for `max_tokens`, so set `max_tokens` close to
   what you need. `SpendBudget(allow_overshoot=True)` brings back the old
   rule: one call may start while any money is left.
2. After the call, the reservation is *settled against what the call really
   used*: the response's `cost_usd`, or, when the model has no price, its
   actual token `usage` priced by the unknown-price policy below. Every retry
   and tool turn is included.
3. If the call fails, the reservation is released and nothing is charged.

**In-flight cap.** A per-user budget lets each user hold at most
`max_in_flight` reservations at once (default 16); the next call raises
`TooManyInFlightError` until one finishes. This stops one user from parking
the whole budget in slow calls. A reservation that is never settled (a worker
crashed) expires after `hold_ttl_seconds` (default 15 minutes).

```python
from ractogateway import SpendBudget, TooManyInFlightError

budget = SpendBudget(max_usd=5.0, max_in_flight=4, hold_ttl_seconds=600)
```

### Models with no known price: one policy

A model missing from the price table is never free. One
`UnknownPricePolicy` decides what it costs, and the same policy is used
everywhere: the estimate before the call, the settlement after it, and
`record()`. Telemetry reports the cost as unknown (`None`), never `$0`.

| `unknown_price=` | Effect |
| --- | --- |
| `"max_known"` (default) | Price the call's real tokens at the highest input and output rates in the table (fail closed, but proportional) |
| `UnknownPricePolicy("fixed", 0.05)` | Charge a fixed amount per call |
| `"reject"` | Refuse the call before it is made (`UnknownModelPriceError`) |
| add the model to the price table | Charge the real price (see [Keeping prices current](#keeping-prices-current)) |

```python
from ractogateway import SpendBudget, UnknownPricePolicy

budget = SpendBudget(max_usd=5.0, unknown_price=UnknownPricePolicy("fixed", 0.05))
```

When a call reports no token usage at all, the reserved estimate is charged.

Use `per_user=False` for one shared budget (no in-flight cap by default).
The default store is in-process. For several workers, pass `store=` an object
with `add(key, amount, window)` and `total(key, window)`, for example one
backed by Redis.

*Changed in 0.4.3:* budgets settle against actual usage, cap in-flight holds
per user and expire stale holds; `unknown_cost_usd=` and
`strict_unknown_price=` are deprecated in favour of `unknown_price=` (they
still work and warn; removal in 0.6.0).
*Changed in 0.4.2:* unpriced models used to cost `$0` against the budget, and
parallel requests could overshoot the limit.

*Changed in 0.4.2:* unpriced models used to cost `$0` against the budget, and
parallel requests could overshoot the limit.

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
- Serving on a non-local address (for example `--host 0.0.0.0`) without
  `--api-key` is refused, because anyone who can reach the port could spend
  your provider credits. If a reverse proxy in front of the gateway already
  checks authentication, pass `--allow-unauthenticated`.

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
