# What's New in 0.4.2 (and How to Upgrade)

0.4.2 is a **stability and safety release**. It adds no big new features.
It fixes the problems found in a deep review of 0.4.0 (cache isolation, cost
accounting, budgets, server defaults, the SQL guard, tool handling), so the
library behaves the way the docs always said it did.

```bash
pip install --upgrade ractogateway      # 0.4.2
```

Most code keeps working unchanged. Read [Do I need to change my code?](#do-i-need-to-change-my-code)
first; the rest of the page explains each change.

## Do I need to change my code?

| If you... | Do this |
| --- | --- |
| Run a **multi-user app** with `exact_cache` / `semantic_cache` | Set `ChatConfig(cache_namespace=<user or tenant id>)`. See [Caches](#caches-keep-users-apart) |
| Use `response_model=` and relied on missing fields being filled in | Catch `ResponseModelValidationError`, or set `allow_autofill=True`. See [Structured output](#structured-output-no-more-made-up-values) |
| Run `ractogateway serve` on `0.0.0.0` (or any non-local address) **without** `--api-key` | Add `--api-key`, or `--allow-unauthenticated` if a proxy in front checks auth |
| Call the HTTP gateway with model names that are **not** configured aliases | Add them to `models`, or set `allow_any_model: true` |
| Use `SpendBudget` with models missing from the price table | Add their prices, or set `unknown_cost_usd=` (they are no longer free) |
| Depend on HTTP 409 or 425 being retried | Add them to `RetryPolicy(retry_statuses=...)` |
| Use `SQLAnalystPipeline` | `pip install "ractogateway[pipelines-sql]"` again to get `sqlglot` (recommended) |

Everything else is automatic.

## Caches keep users apart

**Before:** the exact and semantic caches looked only at the last user message
and the model. Two users asking "what's my balance?" with different
conversation history could get each other's answer.

**Now:** the cache key covers the whole request (history, tools,
attachments, prompt, settings) plus a new `cache_namespace`:

```python
config = ChatConfig(
    user_message="What's my balance?",
    history=history,
    cache_namespace=f"user:{user_id}",
)
```

- Requests with history, tools or attachments are not cached at all unless
  you set a namespace.
- A cache hit is a copy marked `cache_hit=True`, with `cost_usd=0.0`.
- `ChatConfig(use_cache=False)` skips the cache for one call.

Details: {doc}`cache`.

## Structured output: no more made-up values

**Before:** if the model left out a required field, the library quietly
filled it in: `""` for text, `0` for numbers, `False` for booleans. An
invoice total could silently become `0`.

**Now:** the kit retries with the errors and your original request. If the
answer still does not fit your model, `ResponseModelValidationError` is
raised.

```python
from ractogateway.exceptions import ResponseModelValidationError

try:
    result = kit.chat(ChatConfig(user_message=text, response_model=Invoice))
except ResponseModelValidationError:
    ...  # ask the user, log, or fall back
```

Prefer a partial answer? `ChatConfig(allow_autofill=True)` fills missing
text, list and dict fields (never numbers or booleans) and lists them in
`response.autofilled_fields`.

## Costs add up correctly

**Before:** when a call needed a retry or a tool round-trip, `usage` and
`cost_usd` showed only the **last** request, so costs were under-reported.

**Now:** they add up every request made for the call, and the new
`response.provider_calls` says how many there were.

Also new: you can update model prices without a release.

```bash
export RACTOGATEWAY_PRICE_TABLE=/path/prices.json
```

See [Keeping prices current](gateway.md#keeping-prices-current).

## Spend budgets hold under load

**Before:** 50 requests arriving at once could all pass a `SpendBudget`
check before any of them was charged. Models missing from the price table
cost `$0`.

**Now:** each call reserves its estimated cost first, so parallel requests
see each other. Unpriced models are charged the estimate (or
`unknown_cost_usd`), and `strict_unknown_price=True` refuses them. See
[Spend budgets](gateway.md#spend-budgets).

## Tools are safer

- Arguments from the model are checked against your function's type hints
  before it runs. Bad arguments never reach your code.
- In async calls, tools run in parallel, off the event loop, with a 30 s
  timeout and a 20,000-character output cap.
- Results go back in each provider's own tool format, labelled as untrusted
  data, so text inside a tool result is not treated as instructions.

See {doc}`tools`.

## The HTTP gateway is locked down by default

| Setting | 0.4.0 | 0.4.2 |
| --- | --- | --- |
| `allow_any_model` | `true` | `false` (only configured aliases) |
| Public address without `--api-key` | warning | refused (`--allow-unauthenticated` to override) |
| Who is billed for budgets | the `user` field in the request body | the API key |
| Request body size limit | none | 1 MB (`max_body_bytes`) |
| Request timeout | none | 300 s (`request_timeout_s`) |
| Per-client rate limit | none | optional: `max_requests_per_minute` |
| Upstream 5xx error text | sent to the client | hidden (generic message) |

See [OpenAI-compatible HTTP proxy](gateway.md#openai-compatible-http-proxy).

## Fallback and retries behave sensibly

- `FallbackKit` moves to the next provider only for **provider** problems
  (outage, timeout, rate limit, bad key). A bad request or a guardrail block
  is raised at once, because another provider would fail the same way.
- A circuit breaker skips a provider for 30 s after 5 failures in a row.
- `RetryPolicy` no longer retries 409 / 425 and waits for a long
  `Retry-After` only up to `max_retry_after` (120 s).

See [Retries](gateway.md#retries) and [Fallback](gateway.md#fallback-across-providers).

## SQL analyst: a real SQL check

`SQLAnalystPipeline` now **parses** the generated SQL (with `sqlglot`)
instead of searching it for keywords. It blocks system tables, database
introspection functions, recursive queries and accidental cross joins, and
it stops refusing normal queries that merely contain words like `REPLACE` or
a column called `comment`. Each query also gets a 30-second time limit
inside the database (`statement_timeout_s`). See {doc}`pipelines/sql_analyst`.

## Guardrails know more patterns

`PIIRedactor` now finds Indian identifiers (Aadhaar with checksum, PAN, UPI,
passport, +91 phones) and spelled-out emails. `PromptInjectionGuard` sees
through l33tspeak, spacing tricks and base64, and knows German, French and
Spanish phrasings. Both remain best-effort filters, not a compliance control.

## Faster, steadier calls

- Each kit reuses one SDK client (connection pooling) instead of creating
  one per call. Requests time out after 300 s
  (`RACTOGATEWAY_REQUEST_TIMEOUT` to change).
- `achat()` never blocks the event loop.
- All six kits now share one chat and streaming code path, so a fix lands
  everywhere at once.

## Full list

Every change, with audit references: {doc}`changelogs`.
