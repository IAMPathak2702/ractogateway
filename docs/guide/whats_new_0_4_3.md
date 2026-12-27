# What's New in 0.4.3 (and How to Upgrade)

0.4.3 closes the gaps that 0.4.2 left open. Budgets now settle against what a
call really used. Unpriced models follow one rule. Every retry in a request
shares one budget. The rate limiter has no minute boundary to game. The
semantic cache searches a real vector index. The SQL guard stops row
generators. Under the hood the release adds a hardened core with a written
stability and deprecation policy, and release-pipeline checks: signed
artifacts, SBOMs, bandit, pip-audit, strict mypy everywhere and coverage gates.

```bash
pip install --upgrade ractogateway      # 0.4.3
```

## Do I need to change my code?

| If you... | Do this |
| --- | --- |
| Pass `unknown_cost_usd=` or `strict_unknown_price=True` to `SpendBudget` | Nothing yet: they still work but warn. Switch to `unknown_price=` (see [below](#one-rule-for-unpriced-models)) before 0.6.0 |
| Use `RedisRateLimiter` | Nothing. It now uses a sliding window, and counters start fresh after the upgrade. Want the old per-minute counter? `RateLimitConfig(algorithm="fixed")` |
| Read `cost_usd` from telemetry spans for models with no price | Expect `None` instead of `0.0` |
| Run SQL that uses `generate_series` (or another row generator) through `SQLAnalystPipeline` | Set `allow_set_returning_sql=True` |
| Have more than 16 concurrent calls per user through one per-user `SpendBudget` | Raise `max_in_flight=` (or `None` to turn the cap off) |

Everything else is automatic.

## Budgets settle against real usage

**Before:** a call to a model with no price was charged its *estimate*
(prompt length / 4 plus `max_tokens`), however many tokens it really used.

**Now:** after the call the budget looks at the response's token `usage` and
charges what was really used, priced by the unknown-price policy. The
estimate is only charged when the call reported no usage at all.

Two more limits protect a shared budget:

- **In-flight cap**: each user may hold at most `max_in_flight` reservations
  at once (16 by default). One user can no longer park the whole budget in
  slow calls. The next call raises `TooManyInFlightError`.
- **Hold expiry**: a reservation that is never settled (a worker crashed
  mid-call) expires after `hold_ttl_seconds` (15 minutes), so the budget is
  not blocked forever.

```python
from ractogateway import GuardedKit, SpendBudget

budget = SpendBudget(max_usd=5.0, max_in_flight=4, hold_ttl_seconds=600)
kit = GuardedKit(base_kit, budget=budget)
```

## One rule for unpriced models

`UnknownPricePolicy` decides what a call to a model missing from the price
table costs. The same policy is used before the call (the estimate), after it
(the settlement) and by `record()`.

```python
from ractogateway import SpendBudget, UnknownPricePolicy

SpendBudget(5.0)                                              # "max_known" (default)
SpendBudget(5.0, unknown_price=UnknownPricePolicy("fixed", 0.05))
SpendBudget(5.0, unknown_price="reject")                      # refuse such calls
```

`"max_known"` prices the call's real tokens at the highest input and output
rates in the table. You never under-charge, and the charge stays
proportional to use. Telemetry no longer pretends the cost was `$0`: it
reports `None`.

## One retry budget per request

**Before:** a `FallbackKit` of three kits, each with
`RetryPolicy(max_attempts=3)`, could make up to nine provider calls for one
request during an outage.

**Now:** every retry layer draws from one shared `RetryBudget`, so a request
makes at most one first attempt per kit plus the budget.

```python
from ractogateway import FallbackKit, RetryBudget, RetryPolicy

kit = FallbackKit(
    ["anthropic/claude-sonnet-5-5", "openai/gpt-5.5"],
    retry=RetryPolicy(max_attempts=3),
    retry_budget=lambda: RetryBudget(2, max_wait_seconds=10),
)
```

The default is `retry.max_attempts - 1`. See {doc}`gateway`.

## Sliding-window rate limiter

`RedisRateLimiter` used a counter per clock minute, so a user could spend the
limit at 12:00:59 and again at 12:01:00. It now keeps a log of the last
`window_seconds` (default 60) and checks the real last minute, using the
Redis server's clock. See {doc}`redis`.

## Faster semantic cache

`SemanticCache` searches a vector index per scope instead of scanning every
entry in Python: about 0.2 ms per lookup instead of 53 ms with 5,000 entries
(NumPy). `index="faiss"` uses FAISS. See {doc}`cache`.

## SQL guard: no row generators

`generate_series(1, 1e12)` and similar functions create rows from nothing, so
an outer `LIMIT` does not bound the work. They are blocked by default, as
are string amplifiers such as `repeat('x', 1e9)`. Opt in with
`SQLAnalystPipeline(allow_set_returning_sql=True)`. See {doc}`security`.

## Aadhaar numbers

`PIIRedactor` also redacts Aadhaar Virtual IDs. For your own models there is
a validated type that serialises masked:

```python
from pydantic import BaseModel
from ractogateway import AadhaarNumber

class Customer(BaseModel):
    aadhaar: AadhaarNumber

Customer(aadhaar="2345 6789 0124").model_dump()    # {'aadhaar': 'XXXX XXXX 0124'}
```

## Stability, deprecations and the core

- A written [versioning and deprecation policy](versioning.md): deprecated
  APIs warn with `RactoGatewayDeprecationWarning` for at least two minor
  releases before removal.
- The **core** (`pip install ractogateway`, Pydantic only) is held to a
  stricter bar than the extras: an import-boundary test, an 85% coverage gate
  (88.6% today), a public-API snapshot, strict mypy, bandit and pip-audit
  with no ignored advisories.
- Releases are signed with Sigstore, carry GitHub build provenance and ship
  CycloneDX SBOMs. See [Verifying a release](security.md#verifying-a-release-043).

## Bugs fixed

- Gemini tool calls were sent without the `Tool` wrapper the SDK expects.
- Ollama and Hugging Face kits passed reasoning settings to SDKs that do not
  accept them.
- Anthropic SDK 2.x rejected arguments it no longer accepts; they are now
  sent through `extra_body`.

Full list: {doc}`changelogs`.
