# Cost-Aware Routing

`CostAwareRouter` dynamically routes each LLM request to the cheapest model capable of handling the task — without any extra API calls.

## How It Works

You define *tiers* sorted by ascending `max_score`. The router scores the incoming prompt (length, question complexity, keyword signals) and picks the first tier whose `max_score` is ≥ the computed score.

```python
from ractogateway.routing import CostAwareRouter, RoutingTier
from ractogateway import openai_developer_kit as gpt

router = CostAwareRouter([
    RoutingTier(model="gpt-4o-mini", max_score=30),   # simple / short prompts
    RoutingTier(model="gpt-4o",      max_score=70),   # moderate complexity
    RoutingTier(model="o3-mini",     max_score=100),  # complex / fallback
])

kit = gpt.OpenAIDeveloperKit(model="auto", router=router)

# Simple arithmetic → routed to gpt-4o-mini automatically
response = kit.chat(gpt.ChatConfig(user_message="What is 2 + 2?"))
```

Set `model="auto"` to enable routing. A `ValueError` is raised if `model="auto"` is used without a router.

## Cross-Provider Routing

Each provider kit accepts a `router` parameter, so the same pattern works for Google and Anthropic kits:

```python
from ractogateway import google_developer_kit as gemini
from ractogateway.routing import CostAwareRouter, RoutingTier

router = CostAwareRouter([
    RoutingTier(model="gemini-2.5-flash", max_score=40),
    RoutingTier(model="gemini-2.5-pro",   max_score=100),
])

kit = gemini.GoogleDeveloperKit(model="auto", router=router)
```

## Routing vs fallback

The router picks the **cheapest** model that can handle a request.
`FallbackKit` (new in 0.4.0) picks the **next** provider when one fails with
a rate limit, outage or timeout. They combine: put routed kits inside a
fallback chain.

```python
from ractogateway import FallbackKit, RetryPolicy

primary = gemini.GoogleDeveloperKit(model="auto", router=router)
kit = FallbackKit([primary, "openai/gpt-4o-mini"], retry=RetryPolicy(max_attempts=2))
```

See {doc}`gateway` for retries, fallback and one-string model selection.

## Installation

Routing is included in the base install — no extra dependencies required.
